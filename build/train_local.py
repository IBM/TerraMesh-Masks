"""Static preview set of training samples served with the site (no Hugging Face requests for the tour).

Candidates come from the full pick tables (12 per label, 6 per 1° cell) of commit 92a1843, extracted with
  git archive 92a1843 data/train/label data/train/cell | tar -x -C build/out/picks_src
Up to 3 masks per eval label, the rest round-robin over 5° blocks. Masks covering more than 85% of the tile make
poor previews, so they are capped at 10% of the set. Masks are fetched first to test coverage (cached in
build/out/train_cache), then the RGB of accepted samples. Writes data/train/local/<id>.jpg (RGB), <id>_m.png (mask),
<id>_o.png (outline) and data/train/local.json.

  ~/repos/TerraMind-OVS-Pretraining/.venv/bin/python -W ignore build/train_local.py 2>&1 | tee build/out/train_local.log
"""
import glob, io, json, random, shutil, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests, zarr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT, CACHE = ROOT / "build/out/picks_src/data/train", ROOT / "data/train/local", ROOT / "build/out/train_cache"
N_TOTAL, PER_LABEL, FULL, W = 3000, 3, 0.85, 264
MAX_FULL = N_TOTAL // 10
meta = json.loads((ROOT / "data/train/meta.json").read_text())
label = {k: v for f in glob.glob(f"{SRC}/label/*.json") for k, v in json.load(open(f)).items()}
cell = [r for f in sorted(glob.glob(f"{SRC}/cell/*.json")) for rows in json.load(open(f)).values() for r in rows]
eval_labels = sorted({s["label"] for s in json.loads((ROOT / "data/eval/index.json").read_text())["samples"]})

FAILS = [0]
def rng(url, a, n):  # retries with backoff on rate limits / server errors; aborts the run after 200 failures
    for t in range(6):
        try:
            r = requests.get(url, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == n: return r.content
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e: err = repr(e)
        time.sleep(5 * 2 ** t)
    FAILS[0] += 1
    if FAILS[0] > 200: raise SystemExit(f"too many failed requests, last: {err}")
    raise RuntimeError(err)
def mask(r):
    p = CACHE / f"{r['k']}_{r['i']}.npy"
    if not p.exists():
        np.save(p, np.frombuffer(rng(meta["mask"] + r["mt"], r["mo"] + r["ms"] % (W * W) + r["i"] * W * W, W * W), np.uint8).reshape(W, W) > 0)
    return np.load(p)
def masks(rows):  # parallel fetch; failed fetches are dropped
    with ThreadPoolExecutor(4) as ex:
        fs = [ex.submit(mask, r) for r in rows]
    out = []
    for r, f in zip(rows, fs):
        try: out.append((r, f.result()))
        except Exception as e: print("mask fail", r["k"], e)
    return out

CACHE.mkdir(parents=True, exist_ok=True)
picks, seen, n_full = [], set(), 0
def take(r, m):
    global n_full
    full = m.mean() > FULL
    if (r["k"], r["i"]) in seen or (full and n_full >= MAX_FULL): return False
    seen.add((r["k"], r["i"])); picks.append((r, m)); n_full += full
    return True

# 1) eval labels: partial masks first, near-full ones only to fill up
for l in eval_labels:
    cs = sorted(masks(label.get(l, [])), key=lambda rm: rm[1].mean() > FULL)
    n = 0
    for r, m in cs:
        if n < PER_LABEL and take(r, m): n += 1
n_eval = len(picks)

# 2) geography: round-robin over shuffled 5° blocks, one candidate per block per round
blocks = {}
for r in cell: blocks.setdefault((int(r["lon"] // 5), int(r["lat"] // 5)), []).append(r)
random.seed(0)
order = list(blocks); random.shuffle(order)
for k in range(max(map(len, blocks.values()))):
    if len(picks) >= N_TOTAL: break
    for r, m in masks([blocks[b][k] for b in order if k < len(blocks[b])]):
        if len(picks) < N_TOTAL: take(r, m)
print(f"picks {len(picks)} ({n_eval} for eval labels), {n_full} near-full (max {MAX_FULL})")

OLD = {(r["k"], r["l"]): OUT / f"{r['id']}.jpg" for r in json.loads((ROOT / "data/train/local.json").read_text())}
TMP = OUT.with_name("local_new")
def write(job):
    j, (r, m) = job
    old = OLD.get((r["k"], r["l"]))
    if old and old.exists():  # same sample in the previous preview set: reuse its RGB
        shutil.copy(old, TMP / f"{j}.jpg")
    else:
        zf = zipfile.ZipFile(io.BytesIO(rng(meta["rgb"] + r["t"], r["ro"], r["rs"])))
        rgb = zarr.open({n: zf.read(n) for n in zf.namelist()}, mode="r")["bands"][0].transpose(1, 2, 0).astype(np.uint8)
        Image.fromarray(rgb).save(TMP / f"{j}.jpg", quality=82)
    for suf, a in (("_m", m), ("_o", ring(m))):
        b = io.BytesIO(); x = a.astype(np.uint8) * 255; Image.fromarray(np.stack([x, x], -1)).save(b, "PNG", optimize=True)
        (TMP / f"{j}{suf}.png").write_bytes(b.getvalue())
    return {"id": j, "l": r["l"], "c": r["c"], "lat": r["lat"], "lon": r["lon"], "k": r["k"]}
def ring(m, w=2):  # w-px ring just outside the mask (padded, no wrap-around)
    d = np.pad(m, w)
    for _ in range(w): d = d | np.roll(d, 1, 0) | np.roll(d, -1, 0) | np.roll(d, 1, 1) | np.roll(d, -1, 1)
    return d[w:-w, w:-w] & ~m

shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
rows = []
with ThreadPoolExecutor(4) as ex:
    for f in [ex.submit(write, jr) for jr in enumerate(picks)]:
        try: rows.append(f.result())
        except Exception as e: print("rgb fail", e)
rows.sort(key=lambda r: r["id"])
assert len(rows) > 0.95 * len(picks), f"only {len(rows)} of {len(picks)} written, keeping the old set"
shutil.rmtree(OUT); TMP.rename(OUT)  # swap only after a complete build
(ROOT / "data/train/local.json").write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
print(f"wrote {len(rows)} samples, {sum(p.stat().st_size for p in OUT.iterdir()) / 1e6:.1f} MB")
