"""Pinned local download for text-output inference. No remote model code."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

rev = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
repo = "Qwen/Qwen2.5-Omni-3B"
root = Path(__file__).parent / "data" / "qwen"


def fetch(row):
    name = row["rfilename"]
    if "/" in name or name.startswith(".") or name.endswith((".pt",".md")):
        return
    path = root / name
    temp = root / (name+".part")
    if path.exists() and path.stat().st_size == row["size"]:
        return
    for i in range(6):
        offset = temp.stat().st_size if temp.exists() else 0
        try:
            url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true&retry={i}"
            headers = {"Range":f"bytes={offset}-"} if offset else {}
            with requests.get(url,headers=headers,stream=True,timeout=(20,90)) as r:
                print(name,r.status_code,offset,flush=True)
                r.raise_for_status()
                with temp.open("ab" if r.status_code==206 else "wb") as f:
                    for b in r.iter_content(1024*1024):
                        f.write(b)
            if temp.stat().st_size != row["size"]:
                continue
            if "lfs" in row:
                with temp.open("rb") as f:
                    if hashlib.file_digest(f,"sha256").hexdigest()!=row["lfs"]["sha256"]:
                        raise ValueError("checksum failed: "+name)
            temp.replace(path)
            print("verified", name,flush=True)
            return
        except requests.RequestException as e:
            print(name,type(e).__name__,flush=True)
            time.sleep(2+i)
    raise RuntimeError(name)


if __name__=="__main__":
    root.mkdir(parents=True,exist_ok=True)
    r=requests.get(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true",timeout=30)
    r.raise_for_status()
    assert r.json()["sha"]==rev
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, sorted(r.json()["siblings"],key=lambda x:-x["size"])))
