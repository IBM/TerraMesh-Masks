"""Static preview set of training samples served with the site (no Hugging Face requests for the tour).

Picks 3,000 masks from the existing pick buckets (data/train/{label,cell}): up to 3 per eval label, the rest
one per 5° block. Fetches each once from the pinned HF revisions and writes data/train/local/<id>.jpg (RGB),
<id>_m.png (mask), <id>_o.png (outline) plus data/train/local.json.

  ~/repos/TerraMind-OVS-Pretraining/.venv/bin/python build/train_local.py 2>&1 | tee build/out/train_local.log
"""
import glob, io, json, random, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests, zarr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/train/local"
N_TOTAL, PER_LABEL, W = 3000, 3, 264
meta = json.loads((ROOT / "data/train/meta.json").read_text())
label = {k: v for f in glob.glob(f"{ROOT}/data/train/label/*.json") for k, v in json.load(open(f)).items()}
cell = [r for f in sorted(glob.glob(f"{ROOT}/data/train/cell/*.json")) for rows in json.load(open(f)).values() for r in rows]

picks, seen = [], set()
def add(r):
    if (r["k"], r["i"]) not in seen: seen.add((r["k"], r["i"])); picks.append(r)
for l in sorted({s["label"] for s in json.loads((ROOT / "data/eval/index.json").read_text())["samples"]}):
    for r in label.get(l, [])[:PER_LABEL]: add(r)
n_eval = len(picks)
blocks = {}
for r in cell: blocks.setdefault((int(r["lon"] // 5), int(r["lat"] // 5)), []).append(r)
random.seed(0)
order = list(blocks); random.shuffle(order)
k = 0
while len(picks) < N_TOTAL and any(blocks.values()):  # round-robin over blocks
    b = blocks[order[k % len(order)]]; k += 1
    if b: add(b.pop(0))
print(f"picks {len(picks)}: {n_eval} for eval labels, {len(picks) - n_eval} geographic ({len(order)} blocks)")

s = requests.Session()
def rng(url, a, n):
    r = s.get(url, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=60); assert r.status_code == 206 and len(r.content) == n
    return r.content
def png(m):
    a = m.astype(np.uint8) * 255; buf = io.BytesIO()
    Image.fromarray(np.stack([a, a], -1), "LA").save(buf, "PNG", optimize=True); return buf.getvalue()
def ring(m, w=2):  # w-px ring just outside the mask (padded, no wrap-around)
    d = np.pad(m, w)
    for _ in range(w): d = d | np.roll(d, 1, 0) | np.roll(d, -1, 0) | np.roll(d, 1, 1) | np.roll(d, -1, 1)
    return d[w:-w, w:-w] & ~m

def fetch(job):
    j, r = job
    row = {"id": j, "l": r["l"], "c": r["c"], "lat": r["lat"], "lon": r["lon"], "k": r["k"]}
    if (OUT / f"{j}_o.png").exists():  # already fetched (pick order is stable, so ids are too)
        return row
    zf = zipfile.ZipFile(io.BytesIO(rng(meta["rgb"] + r["t"], r["ro"], r["rs"])))
    rgb = zarr.open({n: zf.read(n) for n in zf.namelist()}, mode="r")["bands"][0].transpose(1, 2, 0).astype(np.uint8)
    m = np.frombuffer(rng(meta["mask"] + r["mt"], r["mo"] + r["ms"] % (W * W) + r["i"] * W * W, W * W), np.uint8).reshape(W, W) > 0
    Image.fromarray(rgb).save(OUT / f"{j}.jpg", quality=82)
    (OUT / f"{j}_m.png").write_bytes(png(m)); (OUT / f"{j}_o.png").write_bytes(png(ring(m)))
    return row

OUT.mkdir(parents=True, exist_ok=True)
rows, fails = [], 0
with ThreadPoolExecutor(16) as ex:
    for f in [ex.submit(fetch, jr) for jr in enumerate(picks)]:
        try: rows.append(f.result())
        except Exception as e: fails += 1; print("fail", e)
rows.sort(key=lambda r: r["id"])
(ROOT / "data/train/local.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
print(f"wrote {len(rows)} samples, {fails} failed, {sum(p.stat().st_size for p in OUT.iterdir()) / 1e6:.1f} MB")
