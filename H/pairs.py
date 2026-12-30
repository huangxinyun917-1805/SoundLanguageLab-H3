"""Check recognition and ordering separately on the existing two-event baseline."""
import csv
from pathlib import Path


def evaluate(rows):
    pairs = {}
    for row in rows:
        if row["task"] != "sequence":
            continue
        a, b = row["input"].split(" + ")
        truth = tuple(row["truth"].split())
        pred = tuple(row["prediction"].split())
        if a == b or len(set(truth)) != 2 or len(truth) != 2:
            raise ValueError("Expected two distinct events")
        group = pairs.setdefault(tuple(sorted((a, b))), {})
        if (a, b) in group:
            raise ValueError("Duplicate direction")
        group[a, b] = (truth, sorted(pred) == sorted(truth), pred == truth)
    total = eligible = correct = 0
    for (a, b), group in pairs.items():
        if len(group) != 2 or group[a, b][0] != group[b, a][0][::-1]:
            raise ValueError("Missing or inconsistent reversal")
        recognized = all(x[1] for x in group.values())
        ordered = all(x[2] for x in group.values())
        print(a, b, "recognized:", recognized, "order:", ordered if recognized else "N/A")
        total += 1
        eligible += recognized
        correct += ordered
    return total, eligible, correct


if __name__ == "__main__":
    with Path(__file__).with_name("predictions.csv").open(encoding="utf8", newline="") as f:
        total, eligible, correct = evaluate(csv.DictReader(f))
    print("All pairs:", f"{correct}/{total}" if total else "N/A")
    print("Given both events recognized in both directions:",
          f"{correct}/{eligible}" if eligible else "N/A")
