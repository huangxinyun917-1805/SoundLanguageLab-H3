from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

root = Path(__file__).parent / 'data'
base = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/'
clips = {'dog': ['1-100032-A-0.wav', '2-114280-A-0.wav', '3-136288-A-0.wav'],
         'rain': ['1-17367-A-10.wav', '2-101676-A-10.wav', '3-132852-A-10.wav']}

def get(name):
    target = root / name
    if not target.exists():
        response = requests.get(base + 'audio/' + name, timeout=30)
        response.raise_for_status()
        assert response.content[:4] == b'RIFF'
        target.write_bytes(response.content)

if __name__ == '__main__':
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, sum(clips.values(), [])))