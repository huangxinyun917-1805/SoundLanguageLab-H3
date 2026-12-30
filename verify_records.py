"""Recompute archived scores offline. No model, audio, or external packages."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from H import dev01_score, dev02_score, h3_score

ROOT = Path(__file__).resolve().parent / "H"
RUNS = ROOT / "runs"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    if not __debug__:
        sys.exit("Run without -O to enable scoring checks.")
    total = 0
    for name, expected in [("pilot-01", 38), ("dev-01", 36), ("dev-02", 75)]:
        with (RUNS / name / "qwen.jsonl").open(encoding="utf8") as stream:
            count = sum(isinstance(json.loads(line), dict) for line in stream)
        assert count == expected, (name, count)
        total += count

    with TemporaryDirectory() as tmp:
        for leading, filename in [(False, "h3_qwen_results.csv"), (True, "h3_qwen_leading.csv")]:
            h3_score.score(leading, data=RUNS / "pilot-01", output=Path(tmp))
            assert rows(Path(tmp) / filename) == rows(ROOT / filename), filename

    dev = RUNS / "dev-01"
    scores = dev01_score.score(dev / "qwen.jsonl")
    assert [{k: str(v) for k, v in r.items()} for r in scores] == rows(dev / "scores.csv")
    dev02_score.verify()
    pairs = rows(RUNS / "dev-02/pairs.csv")
    main_pairs = [r for r in pairs if r["pair"] in ("C1", "C2", "P1", "P2")]
    hits = [sum(int(r[key]) for r in main_pairs) for key in ("ab_hits", "ba_hits")]
    assert hits == [7, 6] and len(main_pairs) == 4
    assert sum(int(r["ab_hits"]) + int(r["ba_hits"]) for r in pairs) == 19
    assert all(r["free_ok"] == "False" for r in main_pairs)
    print(f"OK | {total} responses | order 19/24 | main AB 7/8, BA 6/8 | free 0/4")


if __name__ == "__main__":
    main()
