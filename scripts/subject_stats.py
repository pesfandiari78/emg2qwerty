"""
Dataset statistics for the single-user split (subject 89335547), in the style
of Table 1 of the emg2qwerty paper, broken down by Train / Val / Test.

Prints the table in the terminal and saves a LaTeX (booktabs) version to
results/dataset_stats.tex for the NeurIPS report.

Usage (from the repo root, with the emg2qwerty env active):
    python scripts/subject_stats.py
"""

import json
from pathlib import Path

import h5py
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
SPLIT_CONFIG = ROOT / "config" / "user" / "single_user.yaml"
DATA_ROOT = ROOT / "data"
OUT_TEX = ROOT / "results" / "dataset_stats.tex"
SPLITS = ["train", "val", "test"]


def read_session(path: Path) -> dict:
    """Read duration and keystroke count from a session's HDF5 metadata
    (doesn't load the EMG signal itself, so it's fast)."""
    with h5py.File(path, "r") as f:
        attrs = f["emg2qwerty"].attrs
        minutes = float(attrs["duration_mins"])
        keys = len(json.loads(attrs["keystrokes"]))
    return {"minutes": minutes, "keys": keys}


def summarize(sessions: list[dict]) -> dict:
    minutes = [s["minutes"] for s in sessions]
    rates = [s["keys"] / s["minutes"] for s in sessions]
    total_keys = sum(s["keys"] for s in sessions)
    return {
        "sessions": len(sessions),
        "total_hours": sum(minutes) / 60,
        "avg_min": sum(minutes) / len(minutes),
        "max_min": max(minutes),
        "min_min": min(minutes),
        "avg_rate": total_keys / sum(minutes),
        "max_rate": max(rates),
        "min_rate": min(rates),
        "keys": total_keys,
    }


# (label, key, number format, unit) -- None marks a section separator
ROWS = [
    ("Sessions", "sessions", "{:d}", ""),
    None,
    ("Total duration", "total_hours", "{:.2f}", "hours"),
    ("Avg duration per session", "avg_min", "{:.1f}", "minutes"),
    ("Max duration per session", "max_min", "{:.1f}", "minutes"),
    ("Min duration per session", "min_min", "{:.1f}", "minutes"),
    None,
    ("Avg typing rate", "avg_rate", "{:.0f}", "keys/min"),
    ("Max typing rate per session", "max_rate", "{:.0f}", "keys/min"),
    ("Min typing rate per session", "min_rate", "{:.0f}", "keys/min"),
    None,
    ("Total keystrokes", "keys", "{:,d}", ""),
]


def print_table(columns: dict[str, dict]) -> None:
    names = list(columns)
    label_w, col_w = 30, 11
    width = label_w + col_w * len(names) + 10
    print("=" * width)
    print(" " * label_w + "".join(n.rjust(col_w) for n in names) + "  unit")
    print("-" * width)
    for row in ROWS:
        if row is None:
            print("-" * width)
            continue
        label, key, fmt, unit = row
        cells = "".join(fmt.format(columns[n][key]).rjust(col_w) for n in names)
        print(label.ljust(label_w) + cells + "  " + unit)
    print("=" * width)


def write_latex(columns: dict[str, dict], path: Path) -> None:
    names = list(columns)
    lines = [
        r"% Requires \usepackage{booktabs} (already in the NeurIPS template).",
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Statistics of the single-subject data (user 89335547) "
        r"for the provided train/validation/test split.}",
        r"  \label{tab:dataset-stats}",
        r"  \begin{tabular}{l" + "r" * len(names) + "}",
        r"    \toprule",
        "     & " + " & ".join(n for n in names) + r" \\",
        r"    \midrule",
    ]
    for row in ROWS:
        if row is None:
            lines.append(r"    \midrule")
            continue
        label, key, fmt, unit = row
        label_tex = f"{label} ({unit})" if unit else label
        cells = " & ".join(fmt.format(columns[n][key]) for n in names)
        lines.append(f"    {label_tex} & {cells} \\\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    config = OmegaConf.load(SPLIT_CONFIG)
    per_split: dict[str, list[dict]] = {}
    for split in SPLITS:
        per_split[split] = []
        for entry in config.dataset[split]:
            path = DATA_ROOT / f"{entry.session}.hdf5"
            if not path.exists():
                raise FileNotFoundError(f"Missing session file: {path}")
            per_split[split].append(read_session(path))

    columns = {
        "Train": summarize(per_split["train"]),
        "Val": summarize(per_split["val"]),
        "Test": summarize(per_split["test"]),
        "All": summarize([s for split in SPLITS for s in per_split[split]]),
    }

    print_table(columns)
    write_latex(columns, OUT_TEX)
    print(f"\nLaTeX table saved to {OUT_TEX}")


if __name__ == "__main__":
    main()
