"""Export eval samples, predictions, benchmark and label-embedding map for the website.

  ~/repos/TerraMind-OVS-Pretraining/.venv/bin/python build/eval_export.py
"""
import base64, io, json, sys, tarfile
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch, open_clip
from PIL import Image
from rasterio.io import MemoryFile
from sklearn.manifold import TSNE

OVS = Path.home() / "repos/TerraMind-OVS-Pretraining"
EVAL_DIR = OVS / "binary_segmentation_mask/evaluation"
TEST = Path.home() / "repos/TerraMesh-Masks-Eval-fixed"
DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(OVS / "rebuttal"))
from aggregate_benchmark import MODELS, load_model  # noqa: E402

# paper names (TM-OVS-*, S2 = pretrained on S2 + RGB only)
NAMES = {"TM-large-S2": "TM-OVS-L (S2)", "TM-large": "TM-OVS-L", "TM-base": "TM-OVS-B", "TM-small": "TM-OVS-S"}
name = lambda m: NAMES.get(m, m)
unpack = lambda b: np.unpackbits(np.frombuffer(b, np.uint8))
PREDS = {  # model -> (parquet, column, decoder to flat 0/1)
    "TM-large-S2": ("tm_large_s2_s2l2a_predictions.parquet", "TM-large-S2", np.asarray),
    "TM-large": ("tm_large_s2l2a_predictions.parquet", "TM-large", np.asarray),
    "TM-base": ("tm_base_s2l2a_predictions.parquet", "TM-base", np.asarray),
    "TM-small": ("tm_small_s2l2a_predictions.parquet", "TM-small", np.asarray),
    "GeoPixel": ("geopixel_eval_predictions.parquet", "GeoPixel", np.asarray),
    "SegEarth-OV": ("segearth_eval_predictions.parquet", "pred", unpack),
    "DINO Soars": ("dinosoars_eval_predictions.parquet", "pred", unpack),
    "DINOv3.txt": ("dinotxt_eval_predictions.parquet", "DINOv3.txt", np.asarray),
    "RemoteSAM": ("remotesam_eval_predictions.parquet", "pred_mask", np.asarray),
    "SAM-3": ("sam3_eval_predictions_th0_1.parquet", "SAM3", lambda x: np.asarray(x) > 0.1),
}
OTHER = {  # class vocabularies of common EO segmentation datasets
    "LoveDA": ["background", "building", "road", "water", "barren", "forest", "agriculture"],
    "OpenEarthMap": ["bareland", "rangeland", "developed space", "road", "tree", "water", "agriculture land", "building"],
    "iSAID": ["ship", "storage tank", "baseball diamond", "tennis court", "basketball court", "ground track field",
              "bridge", "large vehicle", "small vehicle", "helicopter", "swimming pool", "roundabout",
              "soccer ball field", "plane", "harbor"],
    "Potsdam": ["impervious surfaces", "building", "low vegetation", "tree", "car", "clutter"],
    "DeepGlobe": ["urban land", "agriculture land", "rangeland", "forest land", "water", "barren land"],
    "ESA WorldCover": ["tree cover", "shrubland", "grassland", "cropland", "built-up", "bare / sparse vegetation",
                       "snow and ice", "permanent water bodies", "herbaceous wetland", "mangroves", "moss and lichen"],
    "Dynamic World": ["water", "trees", "grass", "flooded vegetation", "crops", "shrub and scrub", "built", "bare",
                      "snow and ice"],
}


def b64(img, fmt, **kw):
    buf = io.BytesIO(); img.save(buf, fmt, **kw)
    return base64.b64encode(buf.getvalue()).decode()


def mask_png(m):  # alpha-only PNG, coloured in CSS via mask-image
    a = (np.asarray(m).reshape(256, 256) > 0).astype(np.uint8) * 255
    return b64(Image.fromarray(np.stack([a, a], -1), "LA"), "PNG", optimize=True)


def outline(m, w=2):  # w-pixel ring just outside the mask, for overlaying the GT on predictions
    m = np.asarray(m).reshape(256, 256) > 0
    d = np.pad(m, w)  # pad instead of np.roll, which wraps the ring around to the opposite edge
    for _ in range(w):
        d = d | np.roll(d, 1, 0) | np.roll(d, -1, 0) | np.roll(d, 1, 1) | np.roll(d, -1, 1)
    return mask_png(d[w:-w, w:-w] & ~m)


def read_tar(name):
    out = {}
    with tarfile.open(TEST / f"test/{name}.tar") as tf:
        for m in tf.getmembers():
            if m.name.endswith(".tif"):
                with MemoryFile(tf.extractfile(m).read()) as f, f.open() as s:
                    out[Path(m.name).stem] = s.read()
    return out


dump = lambda obj, p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(obj, separators=(",", ":"))))
meta = pd.read_parquet(TEST / "test_metadata.parquet").set_index("file_id")
rgb, gt = read_tar("S2RGB"), read_tar("BINARY_MASK")
preds = {k: pd.read_parquet(EVAL_DIR / f).set_index("sample_id")[c].map(fn) for k, (f, c, fn) in PREDS.items()}
iou = pd.DataFrame({k: load_model(*v)["iou"] for k, v in MODELS.items()})

index = []
for sid, r in meta.iterrows():
    img = Image.fromarray(rgb[sid].transpose(1, 2, 0))
    index.append({"id": sid, "label": r.class_label, "syn": json.loads(r.class_synonyms.replace("'", '"')),
                  "group": r.group_name, "country": r.country, "source": r.source,
                  "lat": round(r.center_lat, 3), "lon": round(r.center_lon, 3), "date": str(r.S2_time.date()),
                  "iou": {name(k): round(float(v) * 100, 1) for k, v in iou.loc[sid].items()},
                  "thumb": b64(img.resize((96, 96), Image.LANCZOS), "JPEG", quality=80)})
    dump({"rgb": b64(img, "JPEG", quality=85), "gt": mask_png(gt[sid][0]), "gtl": outline(gt[sid][0]),
          "pred": {name(k): mask_png(p[sid]) for k, p in preds.items()}}, DATA / f"eval/s/{sid}.json")
dump({"models": [name(m) for m in MODELS], "samples": index}, DATA / "eval/index.json")

# Benchmark: overall + per group, mean and 95% CI
bench = {}
for f in ["benchmark_results.csv", "benchmark_results_by_group.csv"]:
    for r in pd.read_csv(OVS / "rebuttal" / f).itertuples():
        bench.setdefault(r.group, {}).setdefault(name(r.model), {})[r.metric] = [round(r.mean, 1), round(r.ci, 1)]
groups = meta.groupby("group_name").size().to_dict()
dump({"models": [name(m) for m in MODELS], "groups": {g: int(n) for g, n in groups.items()}, "results": bench},
     DATA / "bench.json")

# Label map: model's text encoder (OpenCLIP ViT-B/32, openai), t-SNE
counts = pq.read_table(OVS / "data/TerraMesh/masks_train_metadata.parquet", columns=["class_label"]) \
    .to_pandas().class_label.value_counts()
eval_group = meta.groupby("class_label").group_name.agg(lambda s: s.mode()[0]).to_dict()
labels = list(dict.fromkeys(list(counts[counts >= 10].index) + list(eval_group) + sum(OTHER.values(), [])))
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=dev)
tok = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    emb = torch.cat([model.encode_text(tok([f"a satellite image of {c}." for c in labels[i:i + 512]]).to(dev)).cpu()
                     for i in range(0, len(labels), 512)])
emb = torch.nn.functional.normalize(emb.float(), dim=-1).numpy()
xy = TSNE(2, metric="cosine", init="pca", perplexity=40, random_state=0).fit_transform(emb)
xy = ((xy - xy.min(0)) / (xy.max(0) - xy.min(0))).round(4)
dump({"datasets": list(OTHER), "points": [
    {"l": l, "x": float(x), "y": float(y), "n": int(counts.get(l, 0)), "g": eval_group.get(l),
     "d": [i for i, v in enumerate(OTHER.values()) if l in v]} for l, (x, y) in zip(labels, xy)]},
    DATA / "vocab.json")
print("eval", len(index), "vocab", len(labels))
