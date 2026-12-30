"""Two-reference acoustic baseline with a known boundary."""
import wave
import numpy as np
import pandas as pd
from clips import clips, root

def read(name):
    with wave.open(str(root/name)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1,44100,2)
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)
    assert len(x)==220500
    return x / np.sqrt(np.mean(x*x))

def describe(x):
    # Energy variation and frame-to-frame spectral change.
    frames = x.reshape(-1, 2205)
    energy = np.sqrt((frames**2).mean(axis=1))
    spectrum = abs(np.fft.rfft(frames*np.hanning(2205)))
    spectrum /= spectrum.sum(axis=1,keepdims=True)+1e-10
    return np.array([energy.std(),abs(np.diff(spectrum,axis=0)).sum(axis=1).mean()])

refs = {k:describe(read(v[0])) for k,v in clips.items()}
def predict(x):
    z = describe(x)
    return min(refs,key=lambda k:np.linalg.norm(z-refs[k]))

rows = []
tests = {}
for k,v in clips.items():
    for name in v[1:]:
        tests[name] = read(name)
        rows.append(("single",name,k,predict(tests[name])))
print(rows)
paired = []
for dog, rain in zip(clips["dog"][1:],clips["rain"][1:]):
    correct = []
    for a,b,truth in [(dog,rain,"dog rain"),(rain,dog,"rain dog")]:
        audio = np.concatenate([tests[a], tests[b]])
        guess = " ".join(map(predict,np.split(audio,2)))
        rows.append(("sequence",a+" + "+b,truth,guess))
        correct.append(guess==truth)
    paired.append(all(correct))
df = pd.DataFrame(rows, columns=["task","input","truth","prediction"])
df["correct"] = df.truth==df.prediction
print(df.groupby("task").correct.agg(["sum","size"]), "pairs",paired)
df.to_csv(root.parent/"predictions.csv",index=False)