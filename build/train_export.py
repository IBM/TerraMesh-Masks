"""Join train picks with tar offsets, verify against HF, write the website's bucketed train files.

  ~/repos/TerraMind-OVS-Pretraining/.venv/bin/python build/train_export.py build/out/offsets_s2rgb.csv build/out/offsets_bmask.csv
"""
import json, math, random, sys, urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, BUCKETS = ROOT / "data/train", 256
# Pinned HF revisions: offsets are only valid for these exact files
RGB = "https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh/resolve/ada84038b9d383d44e62fd2ee71a7535e112489e/train/S2RGB/"
MASK = "https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh-Masks/resolve/9e529da0b0303414f5ce697ea3efea14962bb9a9/train/BINARY_MASK/"


def fnv(s):  # same hash as assets/app.js
    h = 0x811C9DC5
    for c in s.encode():
        h = ((h ^ c) * 0x01000193) & 0xFFFFFFFF
    return h


def header_name(url, data_offset):  # the ustar header right before the data holds the member name
    req = urllib.request.Request(url, headers={"Range": f"bytes={data_offset - 512}-{data_offset - 413}"})
    return urllib.request.urlopen(req).read().split(b"\0")[0].decode()


picks = pd.read_parquet(ROOT / "build/out/train_picks.parquet")
picks = picks[picks.label != ""]
# image and mask shards are found by scanning (metadata `tar` is stale), so they can differ
off = pd.read_csv(sys.argv[1]).rename(columns={"tar": "t", "offset": "ro", "size": "rs"}).merge(
    pd.read_csv(sys.argv[2]).rename(columns={"tar": "mt", "offset": "mo", "size": "ms"}), on="key")
df = picks.drop(columns="tar").merge(off, on="key")
print(f"{len(df)} of {len(picks)} picks have offsets")

# Verify a random sample against the live HF files
bad = 0
for r in random.Random(0).sample(list(df.itertuples()), 60):
    bad += header_name(RGB + r.t, r.ro) != f"{r.key}.zarr.zip"
    bad += header_name(MASK + r.mt, r.mo) != f"{r.key}.npy"
assert bad == 0, f"{bad} offsets do not match the HF files; rebuild the index from the current HF shards"

rows = [{"k": r.key, "l": r.label, "i": int(r.mask_idx), "lat": r.lat, "lon": r.lon, "c": r.country, "t": r.t, "mt": r.mt,
         "ro": int(r.ro), "rs": int(r.rs), "mo": int(r.mo), "ms": int(r.ms),
         "cell": f"{math.floor(r.lon)},{math.floor(r.lat)}",  # ponytail: rounded coords; a few picks shift to a neighbour cell
         "why": r.reason} for r in df.itertuples()]
dump = lambda o, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(o, separators=(",", ":"))))
label_b, cell_b = {}, {}
for r in rows:
    cell, why = r.pop("cell"), r.pop("why")
    if "label" in why:
        label_b.setdefault(fnv(r["l"]) % BUCKETS, {}).setdefault(r["l"], []).append(r)
    if "cell" in why:
        cx, cy = map(int, cell.split(","))
        cell_b.setdefault(f"{cx // 10}_{cy // 10}", {}).setdefault(cell, []).append(r)
for b, d in label_b.items(): dump(d, OUT / f"label/{b}.json")
for t, d in cell_b.items(): dump(d, OUT / f"cell/{t}.json")
dump({"rgb": RGB, "mask": MASK, "label_buckets": BUCKETS}, OUT / "meta.json")
print(f"{len(label_b)} label buckets, {len(cell_b)} cell tiles")
