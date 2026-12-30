"""Make two local listening examples from the failed ESC-10 pair."""
import wave
import numpy as np
from clips import clips, root


def samples(name):
    with wave.open(str(root / name), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (44100, 1, 2)
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)
    assert len(x) == 220500
    return x / np.sqrt(np.mean(x**2))


if __name__ == "__main__":
    pair = [samples(clips[k][2]) for k in ("rain", "dog")]
    gain = 0.85 * 32767 / np.max(np.abs(pair))
    waves = []
    for i, order in enumerate((pair, pair[::-1]), start=1):
        path = root / f"listen-{i}.wav"
        pcm = np.rint(np.concatenate(order) * gain).astype("<i2")
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            f.writeframes(pcm.tobytes())
        with wave.open(str(path), "rb") as f:
            assert f.getnframes() == 441000
            waves.append(np.frombuffer(f.readframes(441000), dtype="<i2").reshape(2, -1))
    assert np.array_equal(waves[0], waves[1][::-1])
    print("Verified two 10-second clips with identical halves in opposite order.")
