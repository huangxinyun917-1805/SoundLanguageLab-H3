"""Recreate dev-02 tables offline from the archived prompt log."""
import csv
import json
import math
import re
from pathlib import Path

if __package__:
    from .dev02 import BASE, OUT, PAIRS, FOOD, NATURE, jobs, sources
    from .dev01_score import PATTERNS
else:
    from dev02 import BASE, OUT, PAIRS, FOOD, NATURE, jobs, sources
    from dev01_score import PATTERNS

ARCHIVE = BASE/"runs/dev-02"
WORDS = dict(zip(FOOD+NATURE,PATTERNS+(r"dog[s]?|bark(?:s|ing)?|woof",
                                     r"bird[s]?|birdsong|chirp(?:s|ing)?|tweet(?:s|ing)?")))


def mentioned(text):
    line = re.split(r"[.!?\n]",text.lower(),maxsplit=1)[0]
    return {k for k,v in WORDS.items() if re.search(r"\b(?:"+v+r")\b",line)}


def compute(folder):
    m = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    records = [json.loads(x) for x in (folder/"qwen.jsonl").read_text(encoding="utf8").splitlines()]
    labels = {s:v[1] for s,v in sources().items()}
    assert len(records)==75 and len(m)==23
    for s,y in labels.items():
        assert m[s]["label"]==y and m[s]["end"]-m[s]["start"]+8820==m[s]["samples"]
    for code,(a,b) in PAIRS.items():
        for k,i,j in [(code+"0",a,b),(code+"1",b,a)]:
            assert (m[k]["first"],m[k]["second"])==(i,j)
            assert m[k]["gap_samples"]==11025
            assert m[k]["samples"]==m[i]["samples"]+m[j]["samples"]-8820+11025
    free, choices, priors = {},{},{}
    for r,expected in zip(records,jobs(m),strict=True):
        kind,k,opts,prompt = expected
        assert (r["kind"],r["key"],r["options"],r["prompt"])==expected
        assert r["revision"]=="f75b40e3da2003cdd6e1829b1f420ca70797c34e"
        assert r["sha256"]==(m[k]["sha256"] if k else None)
        if not opts:
            free[k]=mentioned(r["answer"])
            continue
        scores = r["logits"]
        assert len(scores)==len(opts) and all(map(math.isfinite,scores))
        pos = scores.index(max(scores))
        assert r["answer"]=="ABC"[pos]
        if kind=="prior":
            priors.setdefault(tuple(sorted(opts)),{})[opts[0]]=opts[pos]
        else:
            choices.setdefault(k,{})[opts[0]]=(opts[pos],r["answer"])
    singles,pairs,prior_table = [],[],[]
    stable = {}
    for s,y in labels.items():
        pred = [p for p,l in choices[s].values()]
        hits = pred.count(y)
        stable[s]=hits==len(pred)
        singles.append(dict(source_id=s,label=y,correct=hits,trials=len(pred),stable=stable[s],
                            seconds=round(m[s]["samples"]/44100,3)))
    for (a,b),answers in priors.items():
        prior_table.append(dict(event1=a,event2=b,first_option_1=answers[a],
                                first_option_2=answers[b],stable=answers[a]==answers[b]))
    for code,(a,b) in PAIRS.items():
        x,y=labels[a],labels[b]
        k,l=code+"0",code+"1"
        votes=[choices[t][o] for t in (k,l) for o in (x,y)]
        pred=[p for p,letter in votes]
        ab,ba=pred[:2].count(x),pred[2:].count(y)
        if ab==ba==2:
            status="pass"
        elif len(set(pred))==1:
            status="always_"+pred[0]
        elif len(set(letter for p,letter in votes))==1:
            status="always_letter_"+votes[0][1]
        elif ab==ba==0:
            status="reversed"
        else:
            status="mixed"
        pairs.append(dict(pair=code,a=a,b=b,event_a=x,event_b=y,
                          single_ok=stable[a] and stable[b],
                          free_ab=" ".join(sorted(free[k])),free_ba=" ".join(sorted(free[l])),
                          free_ok=free[k]==free[l]=={x,y},ab_hits=ab,ba_hits=ba,
                          votes=" ".join(pred),status=status))
    return {"singles":singles,"pairs":pairs,"prior":prior_table}


def write_tables(folder):
    for name,rows in compute(folder).items():
        with (folder/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def verify():
    for name,rows in compute(ARCHIVE).items():
        with (ARCHIVE/(name+".csv")).open(encoding="utf8",newline="") as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
    print("dev-02: 75 trials and all tables verified")


if __name__=="__main__":
    import sys
    if "--verify" in sys.argv:
        verify()
    else:
        write_tables(OUT)
