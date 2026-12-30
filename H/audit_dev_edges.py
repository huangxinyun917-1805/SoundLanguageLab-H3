"""Measure low-energy edges in dev-01. Never decode holdout audio."""
import csv
from pathlib import Path
import wave
import numpy as np

base = Path(__file__).resolve().parent
run = base / "runs/dev-01"


def edges(path):
    with wave.open(str(path)) as f:
        assert f.getparams()[:4] == (1, 2, 44100, 220500)
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)
    rms = np.sqrt((x.reshape(-1, 882) ** 2).mean(axis=1))
    if rms.max() == 0:
        raise ValueError(f"Silent recording: {path.name}")
    active = np.flatnonzero(rms >= rms.max() / 100)
    return int(active[0]) * 20, int(len(rms) - active[-1] - 1) * 20


if __name__ == "__main__":
    with (run / "split.csv").open(encoding="utf8", newline="") as f:
        dev = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    assert len(dev) == 9
    records = [(r["source_id"], r["category"], *edges(base / "data" / r["filename"])) for r in dev]
    with (base / "dev01_edges.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "category", "leading_ms", "trailing_ms"])
        writer.writerows(records)
