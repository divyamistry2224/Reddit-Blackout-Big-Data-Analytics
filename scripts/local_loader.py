from pathlib import Path
import pandas as pd


def load_completed(task):
    root = Path("data/aggregates") / task
    frames = []
    months = []

    for marker in sorted(root.glob("*/_SUCCESS")):
        month = marker.parent.name.split("=")[1]
        files = sorted(marker.parent.glob("*.parquet"))

        if not files:
            continue

        frame = pd.concat(
            [pd.read_parquet(f) for f in files],
            ignore_index=True
        )

        frames.append(frame)
        months.append(month)

        print(
            f"Loaded {task}: {month}, "
            f"{len(frame):,} rows",
            flush=True
        )

    if not frames:
        raise RuntimeError(f"No completed data for {task}")

    expected = pd.period_range(
        "2023-06", "2024-07", freq="M"
    ).astype(str).tolist()

    if months != expected:
        raise RuntimeError("Expected all 14 months from June 2023 through July 2024.")

    return pd.concat(frames, ignore_index=True), months
