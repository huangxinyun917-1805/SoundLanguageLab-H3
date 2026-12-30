"""Two exploratory can/sip pairs. Different recordings per pair."""
import csv
import wave
import numpy as np
from h3_listen import out, prepare, RATE

sources = [
    ("2-130245-A-34.wav", .6, 3.45),
    ("1-37226-A-29.wav", .85, 2.75),
    ("2-144031-A-34.wav", .05, 1.25),
    ("4-204202-A-29.wav", .02, 2.8),
]

if __name__ == "__main__":
    out.mkdir(parents=True,exist_ok=True)
    xs = [prepare(*s) for s in sources]
    gain = 28000/max(np.abs(x).max() for x in xs)
    pcm = [np.rint(x*gain).astype("<i2") for x in xs]
    pad = np.zeros(RATE//10,dtype="<i2")
    gap = np.zeros(RATE//4,dtype="<i2")
    with (out/"drink.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["file","first","second"])
        for i,order in enumerate([(0,), (1,), (2,), (3,), (1,0), (2,3), (0,1), (3,2)],9):
            name = f"{i:02}.wav"
            parts = [pad,pcm[order[0]]]
            if len(order)==2:
                parts.extend([gap,pcm[order[1]]])
            raw = np.concatenate(parts+[pad]).tobytes()
            with wave.open(str(out/name),"wb") as s:
                s.setparams((1,2,RATE,0,"NONE","not compressed"))
                s.writeframes(raw)
            with wave.open(str(out/name),"rb") as s:
                assert s.readframes(s.getnframes())==raw
            w.writerow([name]+[("can","sip")[j%2] for j in order]+[""]*(2-len(order)))
