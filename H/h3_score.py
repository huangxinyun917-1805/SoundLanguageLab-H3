"""Score first-event choices and audit explicit event mentions separately."""
import csv
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parent
data = root / "data/h3"
# Frozen before inference. Literal mention only, not semantic adjudication.
terms = {
    "dog":r"dog[s]?|bark(?:s|ing)?|woof",
    "bird":r"bird[s]?|birdsong|chirp(?:s|ing)?|tweet(?:s|ing)?",
    "creak":r"creak(?:y|ing|s)?|squeak(?:y|ing|s)?",
    "knock":r"knock(?:s|ing)?",
    "can":r"can[s]?|pull.tab",
    "sip":r"sip(?:s|ping)?|slurp(?:s|ing)?|drink(?:s|ing)?|gulp(?:s|ing)?|swallow(?:s|ing)?",
}


def score(leading=False, data=data, output=root):
    keys = {}
    for name in ("key.csv","drink.csv"):
        with (data/name).open() as f:
            keys.update({r["file"]:[x for x in (r["first"],r["second"]) if x]
                         for r in csv.DictReader(f)})
    logs = [json.loads(x) for x in (data/"qwen.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(logs)==38 and len({(x["kind"],x["file"],x["A"],x["B"]) for x in logs})==38
    found, choices = {}, {}
    file_name = "h3_qwen_leading.csv" if leading else "h3_qwen_results.csv"
    invalid = 0
    with (output/file_name).open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["task","file","A","B","raw_response","mentions_or_choice","match"])
        for r in logs:
            kind,name,a,b,answer = (r[k] for k in ("kind","file","A","B","answer"))
            if not a:
                mentions = {k for k,p in terms.items() if re.search(r"\b(?:"+p+r")\b",answer,re.I)}
                result = " ".join(sorted(mentions))
                match = found[name] = mentions==set(keys[name])
            else:
                m = re.fullmatch(r"([AB])[.!]?",answer.strip(),re.I)
                if leading and not m:
                    m = re.match(r"^([AB])[.!](?:\s|$)",answer.strip())
                if not m and name:
                    invalid += 1
                result = r[m[1].upper()] if m else "invalid"
                match = result==keys[name][0] if name else "NA"
                if name:
                    assert set(keys[name])=={a,b}
                    choices.setdefault(name,[]).append(match)
            w.writerow([kind,name,a,b,answer,result,match])
    assert set(found)==set(keys) and len(choices)==8 and all(len(x)==2 for x in choices.values())
    print(file_name, "invalid audio choices", invalid)
    print("Exact mention set (single / combined):",
          [sum(found[n] for n in keys if len(keys[n])==k) for k in (1,2)],"out of 8 each")
    print("First event:",sum(map(sum,choices.values())),"/ 16 including both option orders")
    for a,b in [(5,7),(6,8),(15,13),(14,16)]:
        x,y = f"{a:02}.wav",f"{b:02}.wav"
        assert keys[x]==keys[y][::-1]
        print(x,y,"both mentioned:",found[x] and found[y],
              "first correct under both option orders:",sum(choices[x]),sum(choices[y]),"out of 2 each")


if __name__=="__main__":
    score()
    score(leading=True)
