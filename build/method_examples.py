"""Example tiles + captions for the "How the dataset was built" section (data/method/).

  <ovs-venv>/bin/python build/method_examples.py [explore] 2>&1 | tee build/out/method_examples.log

Images come from the current HF TerraMesh val shard 000001 (Range requests on the tar),
released masks from the local BINARY_MASK tars, unreleased candidates (discarded / LLM-rejected)
are rasterized from the golden-set candidate parquet. `explore` prints candidate picks + NDVI check.
"""
import ast, io, json, os, sys, tarfile, zipfile
import numpy as np, pandas as pd, requests, shapely, shapely.ops, zarr
from matplotlib import colormaps
from PIL import Image, ImageDraw
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.transform import from_origin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, CACHE = f"{ROOT}/data/method", f"{ROOT}/build/out/hfcache"
HF = "https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh/resolve/main/val/{}/majortom_shard_000001.tar"
OVS = "/Users/blu/repos/TerraMind-OVS-Pretraining/data/TerraMesh"
MASK_TARS = [f"/Users/blu/repos/IBM-TerraMesh-Masks/data/TerraMesh/val/BINARY_MASK/majortom_shard_00000{i}.tar" for i in (1, 2)]
GOLDEN = "/Users/blu/repos/TerraMesh-Masks-WebInterface-GoldenSet/original_parquet_files_golden_set/majortom_shard_000001.parquet"
MAX_KEY = "majortom_val_0000400"
PX = 264 * 264
# Pipeline (TerraMesh-Semantic-Masks/src/filtering/spectral_quality_heuristic.py) multiplies these by 0.6
BAD_NDVI = ("residential urban industrial commercial retail construction brownfield landfill military education school "
            "university college kindergarten hospital clinic doctors cemetery garages parking airport railway station "
            "bus_stop platform pedestrian plaza marketplace prison police townhall fire_station community_centre "
            "research_institute apartments office warehouse manufacture works farmland farmyard meadow crop orchard "
            "vineyard allotments plant_nursery greenhouse_horticulture animal_keeping pasture paddy aquaculture").split()
s = requests.Session()


def hf_index(mod):
    """{key: (data_offset, size)} for the first members of the HF tar (PAX header + ustar header = 1536 B)."""
    path = f"{ROOT}/build/out/hf_index_{mod}.json"
    if os.path.exists(path):
        return json.load(open(path))
    idx, off = {}, 0
    while True:
        h = s.get(HF.format(mod), headers={"Range": f"bytes={off}-{off + 1535}"}).content
        name = h[1024:1124].rstrip(b"\0").decode()
        size = int(h[1024 + 124:1024 + 136].strip(b"\0 "), 8)
        key = name.split(".")[0]
        if key > MAX_KEY:
            break
        idx[key] = (off + 1536, size)
        off += 1536 + (size + 511) // 512 * 512
    json.dump(idx, open(path, "w"))
    return idx


IDX = {}


def load_zarr(mod, key):
    path = f"{CACHE}/{mod}_{key}.zarr.zip"
    if not os.path.exists(path):
        IDX.setdefault(mod, hf_index(mod))
        a, n = IDX[mod][key]
        data = s.get(HF.format(mod), headers={"Range": f"bytes={a}-{a + n - 1}"}).content
        assert len(data) == n
        open(path, "wb").write(data)
    zf = zipfile.ZipFile(path)
    return zarr.open({k: zf.read(k) for k in zf.namelist()}, mode="r")


def sample(key):
    rgb = load_zarr("S2RGB", key)["bands"][0].transpose(1, 2, 0).astype(np.uint8)
    z = load_zarr("S2L2A", key)
    b = dict(zip(z["band"][:], z["bands"][0].astype(np.float32)))
    ndvi = (b["B08"] - b["B04"]) / np.maximum(b["B08"] + b["B04"], 1e-6)
    x, y = z["x"][:], z["y"][:]
    tf = from_origin(x[0] - 5, y[0] + 5, 10, 10)
    return rgb, ndvi, tf, int(z["crs"][()])


MASKS = {}


def released_masks(key):
    if not MASKS:
        for t in MASK_TARS:
            with tarfile.open(t) as tf:
                for m in tf:
                    if m.name.endswith(".npy") and m.name[:-4] <= MAX_KEY:
                        MASKS[m.name[:-4]] = np.load(io.BytesIO(tf.extractfile(m).read())).astype(bool)
    return MASKS[key]


def rasterize(wkb, tf, crs):
    g = shapely.ops.transform(Transformer.from_crs(4326, crs, always_xy=True).transform, shapely.from_wkb(wkb))
    return geometry_mask([g], (264, 264), tf, all_touched=True, invert=True), g.area


def ndvi_agreement(ndvi, m, subtypes="", eps=1e-6):
    """Returns (case, pipeline score, paper-formula score). Pipeline = spectral_quality_heuristic.py."""
    cov = m.mean()
    if cov < 0.001:
        case, code, paper = 1, 1.0, 1.0
    elif cov > 0.85:
        h, _ = np.histogram(ndvi[m], bins=np.linspace(-1, 1, 51))
        p = h[h > 0] / h.sum()
        ent = -(p * np.log2(p)).sum() / np.log2(50)
        case, code, paper = 2, min(ent * 1.6, 1.0), ent
    else:
        d = abs(ndvi[m].mean() - ndvi[~m].mean()) / np.sqrt(ndvi[m].var() + ndvi[~m].var() + eps)
        case, code, paper = 3, 1 / (1 + d), 1 - d
    if any(c in subtypes.lower() for c in BAD_NDVI):
        code *= 0.6
    return case, code, paper


def outline(m):
    e = np.zeros_like(m)
    e[1:] |= m[1:] != m[:-1]; e[:-1] |= m[1:] != m[:-1]
    e[:, 1:] |= m[:, 1:] != m[:, :-1]; e[:, :-1] |= m[:, 1:] != m[:, :-1]
    return e & m


def thick(e):  # 2 px outline
    t = e.copy(); t[1:] |= e[:-1]; t[:, 1:] |= e[:, :-1]
    return t


def blend(img, m, color, a):
    img = img.astype(np.float32)
    img[m] = (1 - a) * img[m] + a * np.array(color)
    return img.clip(0, 255).astype(np.uint8)


def draw(rgb, m, color=(255, 214, 10)):
    """Website style: light translucent fill + 2 px outline; tiny masks get a ring marker."""
    out = blend(blend(rgb, m, color, 0.25), thick(outline(m)), color, 1.0)
    if m.sum() < 40:
        out = ring(out, m, color)
    return out


def ring(img, m, color, r=8):
    im = Image.fromarray(img); r0, c0 = np.argwhere(m).mean(0)
    ImageDraw.Draw(im).ellipse([c0 - r, r0 - r, c0 + r, r0 + r], outline=color, width=2)
    return np.asarray(im)


def draw_llm(rgb, m, area_m2):
    """Like rgb_plus_one_geom in the labelling pipeline: purple fill 0.2 (skipped for ~full patch),
    faint purple outline, green ring for tiny geometries."""
    if m.sum() <= 2:
        return ring(rgb, m, (0, 255, 0), 6)
    out = blend(rgb, m, (128, 0, 128), 0.2) if area_m2 < 6e6 else rgb
    return blend(out, outline(m), (128, 0, 128), 0.6)  # pipeline uses 0.1; raised so it survives JPEG at 264 px


def ndvi_rgb(ndvi, m):
    img = (colormaps["RdYlGn"]((ndvi.clip(-0.2, 0.9) + 0.2) / 1.1)[..., :3] * 255).astype(np.uint8)
    return blend(img, thick(outline(m)), (20, 20, 20), 1.0) if m.mean() < 0.999 else img


def save(name, *tiles):
    im = np.concatenate([t if t.ndim == 3 else np.repeat(t[..., None], 3, -1) for t in tiles], 1) if len(tiles) > 1 else tiles[0]
    if len(tiles) > 1:  # 4 px white gap between sub-images
        parts = [np.pad(t, ((0, 0), (0, 4 if i < len(tiles) - 1 else 0), (0, 0)), constant_values=255) for i, t in enumerate(tiles)]
        im = np.concatenate(parts, 1)
    Image.fromarray(im).save(f"{OUT}/{name}.jpg", quality=85)
    return f"data/method/{name}.jpg"


def tag(subtypes):  # [['natural','water']] -> natural=water
    v = subtypes
    return ", ".join("=".join(map(str, t)) for t in list(v)[:2])


def load_tables():
    meta = pd.read_parquet(f"{OVS}/masks_val_metadata.parquet")
    meta = meta[meta.__key__.str.startswith("majortom_val_") & (meta.__key__ <= MAX_KEY)].copy()
    meta["idx"] = meta.mask_uid.str.rsplit("_", n=1).str[1].astype(int)
    gold = pd.read_parquet(GOLDEN)
    gold = gold[gold.sample_id.isin(meta.sample_id)].copy()
    gold["__key__"] = gold.sample_id.map(dict(zip(meta.sample_id, meta.__key__)))
    rev = pd.read_parquet(f"{OVS}/masks_eval_reviews.parquet")
    rev = rev[rev.file_id.str.startswith("majortom_val_") & (rev.file_id <= MAX_KEY)]
    return meta, gold, rev


def explore():
    meta, gold, rev = load_tables()
    keys = sorted(meta.__key__.unique())[:90]
    rows = []
    for k in keys:
        rgb, ndvi, tf, crs = sample(k)
        ms = released_masks(k)
        for _, r in meta[meta.__key__ == k].iterrows():
            c, code, paper = ndvi_agreement(ndvi, ms[r.idx], str(r.dense_subtypes))
            rows.append((r.mask_uid, r.class_label, ms[r.idx].mean(), c, r.ndvi_agreement, code, paper))
    d = pd.DataFrame(rows, columns=["uid", "label", "cov", "case", "stored", "code", "paper"])
    pd.set_option("display.width", 250, "display.max_rows", 400)
    print(d.round(3).to_string())
    for col in ("code", "paper"):
        print(col, "corr", d.stored.corr(d[col]).round(3), "MAE", (d.stored - d[col]).abs().mean().round(3),
              "within 0.05", ((d.stored - d[col]).abs() < 0.05).mean().round(3))
    print(d.groupby("case")[["stored", "code"]].apply(lambda g: (g.stored - g.code).abs().mean()))
    g = gold.copy(); g["cov"] = g.area / 6.97e6
    print(g[g.sample_quality_mask < 0.5][["__key__", "dense_subtypes", "cov", "sample_quality_mask", "quality_reason"]].to_string(max_colwidth=160))
    print(g[g.heuristic_keep_score == -np.inf][["__key__", "dense_subtypes", "cov", "ndvi_agreement"]].head(30).to_string())
    print(rev[["mask_uid", "class_label", "country", "yes_count", "unsure_count", "no_count"]].to_string())
    print(meta.groupby("__key__").size().loc[lambda x: x == 3].head(30))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
    if sys.argv[1:] == ["explore"]:
        explore()


def gold_row(gold, key, subtype_tag):
    g = gold[(gold.__key__ == key) & (gold.dense_subtypes.map(tag) == subtype_tag)]
    assert len(g) == 1, (key, subtype_tag, len(g))
    return g.iloc[0]


def short(reason, n=120):  # first sentence, capped
    reason = reason.replace("DISCARDED: ", "").split(". ")[0].rstrip(".")
    return reason if len(reason) <= n else reason[:n].rsplit(" ", 1)[0] + "..."


def pct(p):
    return f"{p:.2g}" if p < 10 else f"{p:.0f}"


def ndvi_tile(rgb, ndvi, m):  # square NDVI tile with mask outline and a small RGB inset (top left)
    out = ndvi_rgb(ndvi, m).copy()
    inset = np.asarray(Image.fromarray(draw(rgb, m)).resize((92, 92)))
    out[4:100, 4:100] = 255; out[6:98, 6:98] = inset
    return out


def build():
    meta, gold, rev = load_tables()
    M = meta.set_index("mask_uid")
    steps, check = [], []

    def kept(uid):
        r = M.loc[uid]; k = r.__key__
        rgb, ndvi, tf, crs = sample(k)
        return r, rgb, ndvi, released_masks(k)[r.idx]

    # 1 sources: one sample, its three released masks
    k = "majortom_val_0000024"
    rgb = sample(k)[0]
    ex = [{"img": save("sources_rgb", rgb), "badge": "image", "caption": f"Sentinel-2 tile, {M[M.__key__ == k].country.iloc[0]}"}]
    for i in range(3):
        r, rgb, _, m = kept(f"{k}_mask_{i}")
        ex.append({"img": save(f"sources_mask{i}", draw(rgb, m)), "badge": "OSM" if r.source == "OSM" else r.source,
                   "caption": tag(r.dense_subtypes).split(", ")[-1]})
    steps.append({"id": "sources", "title": "Pair images with map polygons", "short": "~93M candidate polygons (paper)",
                  "text": "Every TerraMesh tile is intersected with Overture and OpenStreetMap polygons, which become candidate masks with their map tags. "
                          "Each released sample keeps up to three masks.", "examples": ex})

    # 2 heuristics: four candidates of one tile and what the sampling score did with them
    k = "majortom_val_0000012"
    rgb, ndvi, tf, crs = sample(k)
    ex = []
    for name, t, badge, why in [("tiny", "infrastructure=bridge, class=bridge", "discarded", "too small for 10 m pixels"),
                                ("crop", "land_cover=crop", "discarded", "low sampling score"),
                                ("full", "land_cover=forest", "downweighted", "covers the whole tile"),
                                ("river", "water=river, class=river", "sampled", "")]:
        r = gold_row(gold, k, t); m, _ = rasterize(r.geometry, tf, crs)
        ex.append({"img": save(f"heuristics_{name}", draw(rgb, m)), "badge": badge,
                   "caption": f"{t.split(', ')[-1].split('=')[1]}, {why or f'{pct(m.mean() * 100)}% of tile'}"})
    steps.append({"id": "heuristics", "title": "Heuristic sampling", "short": "20.2M candidates sent to the LLM",
                  "text": "A sampling score combines a global and local quality prior for each map tag, the polygon size, an NDVI check and a penalty for overrepresented tags. "
                          "Implausible candidates are discarded and up to three masks per tile are sampled for the LLM.", "examples": ex})

    # 3 LLM: rendered like the model input (purple fill, green ring for tiny polygons)
    ex = []
    for uid in ["majortom_val_0000027_mask_2", "majortom_val_0000034_mask_0"]:
        r, rgb, _, m = kept(uid)
        ex.append({"img": save(f"llm_{r.class_label.replace(' ', '_')}", draw_llm(rgb, m, r.area)), "badge": "kept",
                   "caption": f"{r.class_label}, score {r.sample_quality_mask:.1f}"})
    # reasons condensed by hand from quality_reason (printed below for checking)
    for k, t, why in [("majortom_val_0000396", "land_cover=grass", "grass, no visible ground features"),
                      ("majortom_val_0000029", "land_cover=urban", "urban, polygon is a road")]:
        r = gold_row(gold, k, t); rgb, _, tf, crs = sample(k); m, a = rasterize(r.geometry, tf, crs)
        check.append((t, r.quality_reason))
        ex.append({"img": save(f"llm_rejected_{t.split('=')[1]}", draw_llm(rgb, m, a)), "badge": "rejected", "caption": why})
    steps.append({"id": "llm", "title": "LLM validation and labeling", "short": "16.1M masks accepted",
                  "text": "Mistral-Large-3 sees the RGB tile with the polygon in purple plus its map tags, scores the mask quality from 0 to 1 and writes a class label and synonyms. "
                          "Masks scoring at least 0.5 are kept.", "examples": ex})

    # 4 NDVI agreement, one tile per case (NDVI with RGB inset)
    ex = []
    # badge = effect on sampling, which weights by 1 - agreement (run_labelling.py:169)
    cases = [("case1", gold_row(gold, "majortom_val_0000012", "infrastructure=bridge, class=bridge"), "majortom_val_0000012", "case 1 · downweighted", "tiny mask, agreement 1 by default"),
             ("case2", "majortom_val_0000046_mask_0", None, "case 2 · downweighted", "near-full tile with varying NDVI, agreement {a}"),
             ("case3_high", "majortom_val_0000024_mask_0", None, "case 3 · downweighted", "similar to surroundings, agreement {a}"),
             ("case3_low", "majortom_val_0000044_mask_0", None, "case 3 · kept", "stands out from surroundings, agreement {a}")]
    for name, src, k, badge, desc in cases:
        if k:  # unreleased candidate
            rgb, ndvi, tf, crs = sample(k); m, _ = rasterize(src.geometry, tf, crs)
            label, stored, sub = tag(src.dense_subtypes).split("=")[-1], src.ndvi_agreement, str(src.dense_subtypes)
        else:
            r, rgb, ndvi, m = kept(src); label, stored, sub = r.class_label, r.ndvi_agreement, str(r.dense_subtypes)
        case, code, paper = ndvi_agreement(ndvi, m, sub)
        check.append((name, label, m.mean(), case, stored, code, paper))
        ex.append({"img": save(f"ndvi_{name}", ndvi_tile(rgb, ndvi, m)), "badge": badge,
                   "caption": desc.format(a=f"{code:.2f}")})
    steps.append({"id": "ndvi", "title": "NDVI agreement", "short": "A spectral score for every mask",
                  "text": "An NDVI agreement score compares vegetation index statistics inside and outside each mask, with special rules for tiny and near-full masks. "
                          "The agreement is high when the mask looks like its surroundings and low when it stands out, like the ocean. "
                          "Sampling weights each mask by 1 − agreement, so masks that blend in are downweighted.", "examples": ex})

    # 5 expert review: one mask that entered the eval set, three that did not
    ex = []
    R = rev.set_index("mask_uid")
    for uid, badge in [("majortom_val_0000376_mask_2", "kept"), ("majortom_val_0000136_mask_0", "dropped"),
                       ("majortom_val_0000247_mask_1", "dropped"), ("majortom_val_0000203_mask_0", "dropped")]:
        r, rgb, _, m = kept(uid); v = R.loc[uid]
        votes = ", ".join(f"{n} {w}" for n, w in [(v.yes_count, "valid"), (v.unsure_count, "unsure"), (v.no_count, "invalid")] if n)
        ex.append({"img": save(f"review_{uid[-13:]}", draw(rgb, m)), "badge": badge, "caption": f"{v.class_label}, {votes}"})
    steps.append({"id": "review", "title": "Expert review", "short": "2,675 masks reviewed, 523 kept",
                  "text": "Four experts gave 4,211 ratings to 2,675 validation masks. A mask enters the evaluation set only with at least two valid and no invalid votes, "
                          "so a single doubt, for example an object not visible at 10 m, drops it. Deduplication and a cap of 10 masks per label leave 523.", "examples": ex})

    for f in os.listdir(OUT):  # drop images no longer referenced
        if f.endswith(".jpg") and f"data/method/{f}" not in {x["img"] for s in steps for x in s["examples"]}:
            os.remove(f"{OUT}/{f}")
    json.dump(steps, open(f"{OUT}/steps.json", "w"), indent=1, ensure_ascii=False)
    print("Checks (LLM reasons; NDVI: name, label, coverage, case, stored, pipeline-code, paper-formula):")
    for c in check:
        print("  ", c)
    print(json.dumps(steps, indent=1, ensure_ascii=False))
    print("total size KB", sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT)) // 1024)


if __name__ == "__main__" and sys.argv[1:] != ["explore"]:
    build()
