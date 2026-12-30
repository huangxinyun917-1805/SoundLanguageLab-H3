"""Check the 36 trial records and score the nine files, offline."""
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs/dev-01"
CLASSES = ("can_opening", "drinking_sipping", "pouring_water")
PATTERNS = (r"cans?|pull[ -]?tab", r"drinking|sips?|sipping|slurp(?:ing|s)?|gulp(?:ing|s)?|swallow(?:ing|s)?",
            r"pour(?:ing|s|ed)?")


def score(path):
    with (RUN/"split.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    dev = [r for r in rows if r["split"]=="dev"]
    assert Counter(r["split"] for r in rows)=={"dev":9,"excluded":1,"holdout":33}
    assert len(set(r["uploader"] for r in dev))==9
    assert not {r["uploader"] for r in rows if r["split"]=="holdout"} & {
        r["uploader"] for r in rows if r["split"]!="holdout"}
    assert Counter(r["category"] for r in dev)=={c:3 for c in CLASSES}
    raw = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert len(raw)==36 and all(r["revision"]=="f75b40e3da2003cdd6e1829b1f420ca70797c34e" for r in raw)
    output = []
    for meta in dev:
        sid, category = meta["source_id"],meta["category"]
        group = [r for r in raw if r["source_id"]==sid]
        assert len(group)==4 and len({r["sha256"] for r in group})==1
        free, = [r["answer"] for r in group if not r["options"]]
        first = re.split(r"[.!?\n]",free,maxsplit=1)[0].lower()
        keywords = [c for c,p in zip(CLASSES,PATTERNS) if re.search(r"\b(?:"+p+r")\b",first)]
        results = {}
        for r in group:
            opts = tuple(r["options"])
            if not opts:
                continue
            assert opts in [CLASSES[i:]+CLASSES[:i] for i in range(3)]
            logits = r["logits"]
            assert len(logits)==3 and all(map(math.isfinite,logits))
            pos = logits.index(max(logits))
            assert "ABC"[pos]==r["answer"]
            results["ABC"[opts.index(category)]]=opts[pos]
        assert len(results)==3
        correct = sum(p==category for p in results.values())
        status = "stable_correct" if correct==3 else (
            "stable_wrong" if len(set(results.values()))==1 else "unstable")
        output.append(dict(source_id=sid,category=category,first_sentence=first,
                           keyword_hit=keywords==[category],
                           **{"target_"+k:results[k] for k in "ABC"},
                           correct=correct,status=status))
    return output


if __name__=="__main__":
    log = HERE/"data/dev-01/qwen.jsonl"
    table = score(log)
    target = log.with_name("scores.csv")
    with target.open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for category in CLASSES:
        rows = [r for r in table if r["category"]==category]
        print(category, "free keyword",sum(r["keyword_hit"] for r in rows),
              "stable",sum(r["correct"]==3 for r in rows),"hits",sum(r["correct"] for r in rows))
