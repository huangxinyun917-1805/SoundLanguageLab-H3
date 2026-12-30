"""Offline Qwen2.5-Omni pilot. No filenames, keys, or trial IDs enter prompts."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import time
import wave

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np
from scipy.signal import resample_poly
import torch
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from get_qwen import root, rev

directory = root.parent / "h3"
labels = {"can":"a beverage can opening", "sip":"a person taking a sip",
          "dog":"dog barking", "bird":"bird chirping",
          "knock":"knocking", "creak":"a door creaking"}


def trials():
    with (directory/"key.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (directory/"drink.csv").open() as f:
        rows.extend(csv.DictReader(f))
    rng = random.Random(43)
    singles, combined, order, text = [], [], [], []
    for r in rows:
        name = r["file"]
        if not r["second"]:
            singles.append(("single",name,"","","What sound do you hear? Give a short English label."))
            continue
        combined.append(("events",name,"","","Name the two main sounds in this audio. Use short English labels."))
        pair = sorted([r["first"],r["second"]])
        for a,b in (pair,pair[::-1]):
            choices = f" A: {labels[a]}. B: {labels[b]}. Reply with A or B only."
            order.append(("audio",name,a,b,"Which sound occurs first in this recording?"+choices))
            prior = ("prior","",a,b,"Which sound would usually occur first in everyday life?"+choices)
            if prior not in text:
                text.append(prior)
    for block in (singles,combined,order,text):
        rng.shuffle(block)
        yield from block


def prepare(proc, filename, prompt):
    content = []
    kwargs = {}
    if filename:
        with wave.open(str(directory/filename),"rb") as f:
            assert f.getsampwidth()==2 and f.getnchannels()==1
            raw = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("float32")/32768
            audio = resample_poly(raw, 16000, f.getframerate()).astype("float32")
        content.append({"type":"audio"})
        kwargs["audio"] = [audio]
    content.append({"type":"text","text":prompt})
    system = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
              "capable of perceiving auditory and visual inputs, as well as generating text and speech.")
    chat = proc.apply_chat_template([{"role":"system","content":[{"type":"text","text":system}]},
                                   {"role":"user","content":content}],
                                    tokenize=False,add_generation_prompt=True)
    return proc(text=[chat],padding=True,return_tensors="pt",**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--threads",type=int,default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    proc = Qwen2_5OmniProcessor.from_pretrained(str(root),local_files_only=True)
    tasks = list(trials())
    assert len(tasks)==38 and len(set(tasks))==38
    if args.check:
        for kind,name,a,b,prompt in tasks:
            x = prepare(proc,name,prompt)
            assert ("input_features" in x)==bool(name)
        print("Validated all 38 inputs")
        return
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(root), local_files_only=True, dtype=torch.float32,
        low_cpu_mem_usage=True, attn_implementation="sdpa").eval()
    path = directory/"qwen.jsonl"
    history = path.read_text(encoding="utf8").splitlines() if path.exists() else []
    with torch.inference_mode(), path.open("a",encoding="utf8") as out:
        for i,(kind,name,a,b,prompt) in enumerate(tasks):
            task = dict(revision=rev,kind=kind,file=name,A=a,B=b,prompt=prompt)
            if i<len(history):
                old = json.loads(history[i])
                assert all(old[k]==v for k,v in task.items())
                continue
            x = prepare(proc,name,prompt)
            start = time.monotonic()
            y = model.generate(**x, do_sample=False, max_new_tokens=18 if not a else 4)
            answer = proc.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)[0].strip()
            elapsed = round(time.monotonic()-start,2)
            print(i+1,kind,name,a,b,repr(answer),elapsed,flush=True)
            print(json.dumps(dict(task,answer=answer,seconds=elapsed)),file=out,flush=True)


if __name__=="__main__":
    main()
