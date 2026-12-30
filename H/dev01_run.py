"""Nine single clips. No answer keys or file names in the prompt."""
import hashlib
import json
import random
import time
from dev01_samples import BASE, CLASSES, PICKS, split
from h3_qwen import (prepare, root, rev, torch, Qwen2_5OmniProcessor,
                     Qwen2_5OmniThinkerForConditionalGeneration)

folder = BASE/"data/dev-01"
labels = dict(zip(CLASSES, ("Opening a beverage can", "Drinking or sipping",
                           "Pouring water into a container")))


def tasks():
    rows = {r["source_id"]: r for r in split() if r["split"]=="dev"}
    free, choice = [], []
    for sid in PICKS:
        path = BASE/"data"/rows[sid]["filename"]
        common = dict(source_id=sid,revision=rev,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        free.append((path,dict(common,options=[],prompt="What sound do you hear? Give a short English label.")))
        for i in range(3):
            order = CLASSES[i:]+CLASSES[:i]
            opts = " ".join(f"{letter}: {labels[c]}." for letter,c in zip("ABC",order))
            choice.append((path,dict(common,options=list(order),prompt=
                f"Which action best matches this sound? {opts} Reply with A, B or C only.")))
    rng = random.Random(43)
    rng.shuffle(free)
    rng.shuffle(choice)
    return free+choice


def main():
    torch.set_num_threads(4)
    work = tasks()
    log = folder/"qwen.jsonl"
    history = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
    if len(history)>len(work) or any(any(r[k]!=v for k,v in task.items())
                                    for r,(_,task) in zip(history,work)):
        raise ValueError("Existing run differs from the fixed dev-01 protocol")
    if len(history)==len(work):
        print("All trials cached")
        return
    proc = Qwen2_5OmniProcessor.from_pretrained(str(root),local_files_only=True)
    letters = [proc.tokenizer.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(x)==1 for x in letters)
    ids = [x[0] for x in letters]
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        str(root),local_files_only=True,dtype=torch.float32,low_cpu_mem_usage=True,
        attn_implementation="sdpa").eval()
    with torch.inference_mode(), log.open("a",encoding="utf8") as f:
        for i,(path,task) in enumerate(work[len(history):],len(history)+1):
            x = prepare(proc,path,task["prompt"])
            assert "input_features" in x
            start = time.monotonic()
            if task["options"]:
                y = model.generate(**x,do_sample=False,max_new_tokens=1,
                                   return_dict_in_generate=True,output_logits=True)
                logits = y.logits[0][0,ids].tolist()
                task.update(logits=logits, answer="ABC"[logits.index(max(logits))],
                            raw_first=proc.tokenizer.decode(y.sequences[0,-1:]))
            else:
                y = model.generate(**x,do_sample=False,max_new_tokens=18)
                answer = proc.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)[0].strip()
                task.update(answer=answer)
            task["seconds"]=round(time.monotonic()-start,2)
            print(json.dumps(task),file=f,flush=True)
            print(i,task["source_id"],repr(task["answer"]),task["seconds"],flush=True)


if __name__=="__main__":
    main()
