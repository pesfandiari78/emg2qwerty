# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData, WindowedEMGDataset
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    CNNEncoder,
    LSTMEncoder,
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
)
from emg2qwerty.transforms import Transform


class WindowedEMGDataModule(pl.LightningDataModule):
    def __init__(
        self,
        window_length: int,
        padding: tuple[int, int],
        batch_size: int,
        num_workers: int,
        train_sessions: Sequence[Path],
        val_sessions: Sequence[Path],
        test_sessions: Sequence[Path],
        train_transform: Transform[np.ndarray, torch.Tensor],
        val_transform: Transform[np.ndarray, torch.Tensor],
        test_transform: Transform[np.ndarray, torch.Tensor],
    ) -> None:
        super().__init__()

        self.window_length = window_length
        self.padding = padding

        self.batch_size = batch_size
        self.num_workers = num_workers

        self.train_sessions = train_sessions
        self.val_sessions = val_sessions
        self.test_sessions = test_sessions

        self.train_transform = train_transform
        self.val_transform = val_transform
        self.test_transform = test_transform

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.train_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=True,
                )
                for hdf5_path in self.train_sessions
            ]
        )
        self.val_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.val_transform,
                    window_length=self.window_length,
                    padding=self.padding,
                    jitter=False,
                )
                for hdf5_path in self.val_sessions
            ]
        )
        self.test_dataset = ConcatDataset(
            [
                WindowedEMGDataset(
                    hdf5_path,
                    transform=self.test_transform,
                    # Feed the entire session at once without windowing/padding
                    # at test time for more realism
                    window_length=None,
                    padding=(0, 0),
                    jitter=False,
                )
                for hdf5_path in self.test_sessions
            ]
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        # Test dataset does not involve windowing and entire sessions are
        # fed at once. Limit batch size to 1 to fit within GPU memory and
        # avoid any influence of padding (while collating multiple batch items)
        # in test scores.
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=WindowedEMGDataset.collate,
            pin_memory=True,
            persistent_workers=True,
        )


class TDSConvCTCModule(pl.LightningModule):
    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        block_channels: Sequence[int],
        kernel_width: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Model
        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            TDSConvEncoder(
                num_features=num_features,
                block_channels=block_channels,
                kernel_width=kernel_width,
            ),
            # (T, N, num_classes)
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class CNNCTCModule(TDSConvCTCModule):
    """Part (a): same pipeline as the TDS baseline (SpectrogramNorm ->
    rotation-invariant MLP per band -> encoder -> Linear -> LogSoftmax, trained
    with CTC), but the TDS encoder is replaced with a dilated residual 1D CNN
    (`CNNEncoder`). Training/validation/test steps, CTC loss, decoding, metrics
    and optimizer setup are all inherited unchanged from `TDSConvCTCModule`.

    The CNN uses "same" padding (no striding), so the output length equals the
    input length and the inherited CTC length computation stays correct.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_channels: int,
        kernel_size: int,
        dilations: Sequence[int],
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        # Skip TDSConvCTCModule.__init__ (it builds the TDS model) and
        # initialize the LightningModule directly.
        pl.LightningModule.__init__(self)
        # Pass hyperparameters explicitly: Lightning's automatic argument
        # detection doesn't work when the parent __init__ is bypassed.
        self.save_hyperparameters(
            {
                "in_features": in_features,
                "mlp_features": mlp_features,
                "hidden_channels": hidden_channels,
                "kernel_size": kernel_size,
                "dilations": dilations,
                "dropout": dropout,
                "optimizer": optimizer,
                "lr_scheduler": lr_scheduler,
                "decoder": decoder,
            }
        )

        num_features = self.NUM_BANDS * mlp_features[-1]
        encoder = CNNEncoder(
            num_features=num_features,
            hidden_channels=hidden_channels,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
        )

        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.model = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T, N, hidden_channels)
            encoder,
            # (T, N, num_classes)
            nn.Linear(encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )


class LSTMCTCModule(TDSConvCTCModule):
    """Part (a): recurrent model. Same front end as the TDS baseline
    (SpectrogramNorm -> rotation-invariant MLP per band), followed by a stacked
    bidirectional LSTM, then Linear -> LogSoftmax, trained with CTC. Training,
    validation, test steps, CTC loss, decoding, metrics and optimizer setup are
    inherited from `TDSConvCTCModule`.

    The LSTM doesn't change the sequence length, so the inherited CTC length
    computation stays correct.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        # Skip TDSConvCTCModule.__init__ (it builds the TDS model) and
        # initialize the LightningModule directly.
        pl.LightningModule.__init__(self)
        # Pass hyperparameters explicitly: Lightning's automatic argument
        # detection doesn't work when the parent __init__ is bypassed.
        self.save_hyperparameters(
            {
                "in_features": in_features,
                "mlp_features": mlp_features,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "bidirectional": bidirectional,
                "dropout": dropout,
                "optimizer": optimizer,
                "lr_scheduler": lr_scheduler,
                "decoder": decoder,
            }
        )

        num_features = self.NUM_BANDS * mlp_features[-1]

        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.frontend = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
        )
        # (T, N, hidden_size * num_directions)
        self.encoder = LSTMEncoder(
            num_features=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        # (T, N, num_classes)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self._current_input_lengths: torch.Tensor | None = None

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        if input_lengths is None:
            # Set by _step below for the current batch (None at plain inference,
            # in which case the LSTM runs without packing).
            input_lengths = self._current_input_lengths
        x = self.frontend(inputs)
        x = self.encoder(x, input_lengths)
        return self.head(x)

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        # The inherited _step calls self.forward(inputs) without lengths, so
        # store this batch's lengths for forward() to use. This lets the LSTM
        # pack sequences and ignore the zero padding added by collate.
        self._current_input_lengths = batch["input_lengths"]
        try:
            return super()._step(phase, batch, *args, **kwargs)
        finally:
            self._current_input_lengths = None


class CNNLSTMCTCModule(LSTMCTCModule):
    """Part (a): CNN + LSTM hybrid. Same front end as the TDS baseline
    (SpectrogramNorm -> rotation-invariant MLP per band), then a dilated
    residual 1D CNN that extracts local temporal features (~1 s receptive
    field), then a bidirectional LSTM that models longer-range context across
    the window, then Linear -> LogSoftmax, trained with CTC.

    forward() and _step() (including LSTM sequence packing) are inherited from
    `LSTMCTCModule`; training, CTC loss, decoding, metrics and optimizer setup
    come from `TDSConvCTCModule`. Neither the CNN ("same" padding, no stride)
    nor the LSTM changes the sequence length, so CTC length bookkeeping holds.
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        cnn_channels: int,
        kernel_size: int,
        dilations: Sequence[int],
        lstm_hidden_size: int,
        lstm_num_layers: int,
        bidirectional: bool,
        dropout: float,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        # Skip the parent __init__ methods (they build other models) and
        # initialize the LightningModule directly.
        pl.LightningModule.__init__(self)
        # Pass hyperparameters explicitly: Lightning's automatic argument
        # detection doesn't work when the parent __init__ is bypassed.
        self.save_hyperparameters(
            {
                "in_features": in_features,
                "mlp_features": mlp_features,
                "cnn_channels": cnn_channels,
                "kernel_size": kernel_size,
                "dilations": dilations,
                "lstm_hidden_size": lstm_hidden_size,
                "lstm_num_layers": lstm_num_layers,
                "bidirectional": bidirectional,
                "dropout": dropout,
                "optimizer": optimizer,
                "lr_scheduler": lr_scheduler,
                "decoder": decoder,
            }
        )

        num_features = self.NUM_BANDS * mlp_features[-1]
        cnn = CNNEncoder(
            num_features=num_features,
            hidden_channels=cnn_channels,
            kernel_size=kernel_size,
            dilations=dilations,
            dropout=dropout,
        )

        # inputs: (T, N, bands=2, electrode_channels=16, freq)
        self.frontend = nn.Sequential(
            # (T, N, bands=2, C=16, freq)
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            # (T, N, bands=2, mlp_features[-1])
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            # (T, N, num_features)
            nn.Flatten(start_dim=2),
            # (T, N, cnn_channels): local temporal features
            cnn,
        )
        # (T, N, lstm_hidden_size * num_directions): long-range context
        self.encoder = LSTMEncoder(
            num_features=cnn.out_features,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        # (T, N, num_classes)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        self._current_input_lengths: torch.Tensor | None = None

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )
