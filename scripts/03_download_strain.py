"""Download GWOSC strain (H1, L1, V1; O3a, 4 kHz, HDF5) for six hours either side of GW190728.

Files go to data/raw/ exactly as GWOSC serves them, listed in data/raw/MANIFEST.json
(url, bytes, sha256).  Complete files are skipped, so a rerun resumes after an
interruption.  Standard library only.

From the repository root:  python scripts/03_download_strain.py
"""
import hashlib
import json
import time
import urllib.request

import paths

EVENT_GPS = 1248331528.5
HALF_WINDOW = 6 * 3600
DETECTORS = ("H1", "L1", "V1")
RAW = paths.ROOT / "data" / "raw"


def file_list(det):
    start, end = int(EVENT_GPS - HALF_WINDOW), int(EVENT_GPS + HALF_WINDOW)
    url = f"https://gwosc.org/archive/links/O3a_4KHZ_R1/{det}/{start}/{end}/json/"
    with urllib.request.urlopen(url, timeout=120) as r:
        return [f for f in json.load(r)["strain"] if f["format"] == "hdf5"]


def download(url, dest, attempts=4):
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(part, "wb") as out:
                size = int(r.headers["Content-Length"])
                while chunk := r.read(1 << 20):
                    out.write(chunk)
            if part.stat().st_size != size:
                raise IOError(f"got {part.stat().st_size} of {size} bytes")
            part.replace(dest)
            return
        except Exception as err:  # timeouts and truncated transfers happen; retry
            print(f"  attempt {attempt} failed: {err}", flush=True)
            time.sleep(30)
    raise RuntimeError(f"could not download {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


RAW.mkdir(parents=True, exist_ok=True)
manifest_path = RAW / "MANIFEST.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
todo = sorted((f for det in DETECTORS for f in file_list(det)),
              key=lambda f: abs(f["GPSstart"] + 2048 - EVENT_GPS))  # the event's files first
for i, f in enumerate(todo, 1):
    name = f["url"].rsplit("/", 1)[1]
    dest = RAW / name
    if name in manifest and dest.exists() and dest.stat().st_size == manifest[name]["bytes"]:
        continue
    print(f"[{i}/{len(todo)}] {name}", flush=True)
    download(f["url"], dest)
    manifest[name] = dict(url=f["url"], detector=f["detector"], gps_start=f["GPSstart"],
                          bytes=dest.stat().st_size, sha256=sha256(dest))
    manifest_path.write_text(json.dumps(manifest, indent=1))
print(f"done: {len(manifest)} files, {sum(m['bytes'] for m in manifest.values()) / 1e9:.2f} GB")
