"""CPU acoustic baseline using only the waveform, without a known cut point."""
import csv
import hashlib
from pathlib import Path
import wave
import requests
import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE = "https://huggingface.co/mydubber-org/yamnet-onnx/resolve/fc1697c7001385c7aead5a7411cf0474a4812a5d/"
GROUPS = {"dog":[69,70], "bird":[106,107,108], "knock":[353], "creak":[480]}
THRESHOLD = .10


def model_path():
    path = DATA / "yamnet.onnx"
    raw = path.read_bytes() if path.exists() else requests.get(BASE+path.name,timeout=60).content
    if hashlib.sha256(raw).hexdigest() != "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd":
        raise ValueError("YAMNet checksum mismatch")
    if not path.exists():
        path.write_bytes(raw)
    return str(path)


def predict(session, path):
    with wave.open(str(path), "rb") as f:
        assert f.getnchannels()==1 and f.getsampwidth()==2
        x = np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype("float32") / 32768
        x = resample_poly(x,16000,f.getframerate()).astype("float32")
    x = np.pad(x, (0,max(0,15600-len(x))))
    scores = session.run(["output_0"], {"waveform":x})[0]
    traces = {k:scores[:,idx].max(axis=1) for k,idx in GROUPS.items()}
    detected = sorted((int(v.argmax()),k) for k,v in traces.items() if v.max()>=THRESHOLD)
    names = [k for _,k in detected]
    tied = len(set(t for t,_ in detected)) < len(detected)
    return names,tied,{k:float(v.max()) for k,v in traces.items()}


if __name__=="__main__":
    session = ort.InferenceSession(model_path(), providers=["CPUExecutionProvider"])
    base = DATA / "h3"
    with (base/"key.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (ROOT/"h3_audio.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["file","truth","detected","exact_set","order_correct",*GROUPS])
        for row in rows:
            names,tie,peaks = predict(session,base/row["file"])
            truth = list(filter(None,[row["first"],row["second"]]))
            ok = set(names)==set(truth)
            order = "NA" if not ok or len(truth)==1 else (not tie and names==truth)
            writer.writerow([row["file"]," ".join(truth),("tie " if tie else "")+" ".join(names),
                             ok,order,*[round(v,5) for v in peaks.values()]])
