"""Build paired stimuli and run the fixed dev-02 protocol locally."""
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import wave

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = DATA / "dev-02"
PAIRS = {"C1":("148932","56270"), "C2":("179836","243036"),
         "P1":("108451","56270"), "P2":("145719","243036"),
         "F1":("236299","133977"), "N1":("100032","181132")}
FOOD = ("can_opening","drinking_sipping","pouring_water")
NATURE = ("dog","bird")
LABELS = dict(zip(FOOD+NATURE, ("Opening a beverage can","Drinking or sipping",
              "Pouring water into a container","A dog barking","A bird chirping")))


def sources():
    with (BASE/"runs/dev-01/split.csv").open(encoding="utf8") as f:
        src = {r["source_id"]:(r["filename"],r["category"],0,220500)
               for r in csv.DictReader(f) if r["split"]=="dev"}
    assert len(src)==9
    src.update({"100032":("1-100032-A-0.wav","dog",97020,114660),
                "181132":("3-181132-A-14.wav","bird",11025,72765)})
    return src


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    import numpy as np
    OUT.mkdir(exist_ok=True)
    def bounds(x):
        energy = np.sqrt((x.astype(float).reshape(-1,882)**2).mean(axis=1))
        assert energy.max()>0
        ix = np.flatnonzero(energy>=energy.max()/100)
        return int(ix[0])*882, (int(ix[-1])+1)*882
    clips, manifest = {}, {}
    for sid,(name,cat,start,end) in sources().items():
        p = DATA/name
        with wave.open(str(p)) as f:
            assert f.getparams()[:4]==(1,2,44100,220500)
            x = np.frombuffer(f.readframes(220500),dtype="<i2").astype(float)[start:end]
        lo,hi = bounds(x)
        x = x[lo:hi].copy()
        ramp = np.linspace(0,1,220)
        x[:220] *= ramp
        x[-220:] *= ramp[::-1]
        lo2,hi2 = bounds(x)
        x = x[lo2:hi2]
        clips[sid] = x / np.sqrt(np.mean(x*x))
        manifest[sid] = dict(file=name,label=cat,source_sha256=digest(p),
                             start=start+lo+lo2,end=start+lo+hi2)
    gain = 28000/max(abs(x).max() for x in clips.values())
    pcm = {s:np.rint(x*gain).astype("<i2") for s,x in clips.items()}
    pad, gap = bytes(4410*2), bytes(11025*2)
    def save(key, raw):
        p = OUT/(key+".wav")
        with wave.open(str(p),"wb") as f:
            f.setparams((1,2,44100,0,"NONE","not compressed"))
            f.writeframes(pad+raw+pad)
        with wave.open(str(p)) as f:
            assert f.readframes(f.getnframes())==pad+raw+pad
        manifest[key].update(sha256=digest(p),samples=len(raw)//2+8820)
    for s,x in pcm.items():
        assert bounds(x)==(0,len(x))
        save(s,x.tobytes())
    for code,pair in PAIRS.items():
        for n,(a,b) in enumerate((pair,pair[::-1])):
            key = code+str(n)
            manifest[key] = dict(first=a,second=b,gap_samples=11025)
            save(key,pcm[a].tobytes()+gap+pcm[b].tobytes())
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print("Verified 11 single clips, 12 sequences, 250 ms gaps",flush=True)
    return manifest


def jobs(m):
    single, free, order, prior = [],[],[],[]
    def question(kind,key,opts):
        stem = {"single":"Which action best matches this sound?",
                "order":"Which sound occurs first in this recording?",
                "prior":"Which sound would usually occur first in everyday life?"}[kind]
        letters = "ABC"[:len(opts)]
        choices = " ".join(f"{c}: {LABELS[k]}." for c,k in zip(letters,opts))
        return kind,key,list(opts),stem+" "+choices+" Reply with "+("A, B or C" if len(opts)==3 else "A or B")+" only."
    for sid in sources():
        opts = FOOD if m[sid]["label"] in FOOD else NATURE
        for i in range(len(opts)):
            single.append(question("single",sid,opts[i:]+opts[:i]))
    for code,(a,b) in PAIRS.items():
        opts = (m[a]["label"],m[b]["label"])
        for k in (code+"0",code+"1"):
            free.append(("free",k,[],"Name the two main sounds in this audio. Use short English labels."))
            order.extend(question("order",k,o) for o in (opts,opts[::-1]))
    for opts in (FOOD[:2],FOOD[1:][::-1],NATURE,FOOD[::2]):
        prior.extend(question("prior","",o) for o in (opts,opts[::-1]))
    assert list(map(len,(single,free,order,prior)))==[31,12,24,8]
    rng = random.Random(43)
    for block in (single,free,order,prior):
        rng.shuffle(block)
        yield from block


def run():
    m = build()
    from h3_qwen import (prepare,root,rev,torch,Qwen2_5OmniProcessor,
                          Qwen2_5OmniThinkerForConditionalGeneration)
    torch.set_num_threads(4)
    log = OUT/"qwen.jsonl"
    old = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    proc = Qwen2_5OmniProcessor.from_pretrained(str(root),local_files_only=True)
    letters = [proc.tokenizer.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(x)==1 for x in letters)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(root),local_files_only=True,dtype=torch.float32,low_cpu_mem_usage=True,
        attn_implementation="sdpa").eval()
    with torch.inference_mode(),log.open("a",encoding="utf8") as f:
        for i,(kind,key,opts,prompt) in enumerate(jobs(m)):
            row = dict(kind=kind,key=key,options=opts,prompt=prompt,revision=rev,
                       sha256=m[key]["sha256"] if key else None)
            if i<len(old):
                assert all(old[i][k]==v for k,v in row.items())
                continue
            x = prepare(proc,OUT/(key+".wav") if key else None,prompt)
            assert ("input_features" in x)==bool(key)
            start = time.monotonic()
            if opts:
                y = model.generate(**x,do_sample=False,max_new_tokens=1,
                                   return_dict_in_generate=True,output_logits=True)
                scores = y.logits[0][0,[v[0] for v in letters[:len(opts)]]].tolist()
                row.update(logits=scores,answer="ABC"[scores.index(max(scores))],
                           raw_first=proc.tokenizer.decode(y.sequences[0,-1:]))
            else:
                y = model.generate(**x,do_sample=False,max_new_tokens=18)
                row["answer"]=proc.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)[0].strip()
            row["seconds"]=round(time.monotonic()-start,2)
            print(json.dumps(row),file=f,flush=True)
            print(i+1,kind,key,opts,row["answer"],flush=True)


if __name__=="__main__":
    run()
