"""Build a local listening check. The answer key stays outside model inputs."""
from pathlib import Path
import csv
import wave
import numpy as np
from clips import root, get
from listen import samples

RATE = 44100
sources = {
    "knock": ("1-52290-A-30.wav", 0, 1.88),
    "creak": ("5-173568-A-33.wav", 0, 1.04),
    "dog": ("1-100032-A-0.wav", 2.2, 2.60),
    "bird": ("3-181132-A-14.wav", .25, 1.65),
}
out = root / "h3"


def prepare(name, start, end):
    get(name)
    x = samples(name)[round(start*RATE):round(end*RATE)].copy()
    ramp = np.linspace(0, 1, 220)
    x[:220] *= ramp
    x[-220:] *= ramp[::-1]
    return x / np.sqrt(np.mean(x*x))


def main():
    out.mkdir(parents=True, exist_ok=True)
    audio = {k: prepare(*v) for k,v in sources.items()}
    gain = 28000 / max(np.abs(x).max() for x in audio.values())
    pcm = {k:np.rint(x*gain).astype("<i2") for k,x in audio.items()}
    pad = np.zeros(RATE//10, dtype="<i2")
    gap = np.zeros(RATE//4, dtype="<i2")
    items = [("bird",), ("creak",), ("knock",), ("dog",),
             ("creak","knock"), ("dog","bird"), ("knock","creak"), ("bird","dog")]
    cards = []
    with (out/"key.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "first", "second"])
        for i, events in enumerate(items, 1):
            name = f"{i:02}.wav"
            parts = [pad, pcm[events[0]]]
            if len(events)==2:
                parts.extend([gap,pcm[events[1]]])
            x = np.concatenate(parts+[pad])
            with wave.open(str(out/name), "wb") as w:
                w.setparams((1,2,RATE,0,"NONE","not compressed"))
                w.writeframes(x.tobytes())
            with wave.open(str(out/name), "rb") as w:
                assert w.readframes(w.getnframes()) == x.tobytes()
            writer.writerow([name,events[0],events[1] if len(events)==2 else ""])
            if i in (1,5):
                cards.append("<h2>"+("单独听" if i==1 else "听先后")+"</h2>")
            cards.append(f'<div><b>{i:02}</b><audio controls preload="none" src="{name}"></audio></div>')
    template = Path(__file__).with_name("h3_listen.html").read_text(encoding="utf8")
    (out/"index.html").write_text(template.replace("<!--players-->", "".join(cards)),encoding="utf8")
    print("H/data/h3/index.html |",len(items),"verified WAV files")


if __name__ == "__main__":
    main()
