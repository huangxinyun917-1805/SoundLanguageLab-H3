"""Freeze the uploader split and fetch only the nine development recordings."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUN = BASE / "runs/dev-01"
CLASSES = ("can_opening", "drinking_sipping", "pouring_water")
PICKS = ("148932","179836","236299","56270","133977","243036","108451","145719","205589")
PILOT = {"fultron12","timgormly","sagetyrtle","scottc6115"}


def split():
    with (BASE/"h3_candidates.csv").open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["uploader"] = r["credit"].rsplit(" by ",1)[1].casefold()
    selected = {r["source_id"]:r for r in rows if r["source_id"] in PICKS}
    authors = {r["uploader"] for r in selected.values()}
    assert len(rows)==43 and len(authors)==9 and not authors & PILOT
    assert all(selected[k]["category"]==CLASSES[i//3] for i,k in enumerate(PICKS))
    for r in rows:
        if r["source_id"] in PICKS:
            r["split"]="dev"
        elif r["uploader"] in PILOT | authors:
            r["split"]="excluded"
        else:
            r["split"]="holdout"
    return rows


if __name__=="__main__":
    from clips import get, root
    import wave
    rows = split()
    target = root/"dev-01"
    target.mkdir(parents=True,exist_ok=True)
    names = [r["filename"] for r in rows if r["split"]=="dev"]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get,names))
    for name in names:
        with wave.open(str(root/name)) as w:
            assert w.getparams()[:4]==(1,2,44100,220500)
            assert len(w.readframes(220500))==441000
    print("Verified",len(names),"5-second WAV files")
