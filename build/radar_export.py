"""Per-label mean mIoU per model for the radar plots (data/radar.json), as in the supplementary figure.

  ~/repos/TerraMind-OVS-Pretraining/.venv/bin/python build/radar_export.py
"""
import json, sys
from pathlib import Path
import pandas as pd

OVS = Path.home() / "repos/TerraMind-OVS-Pretraining"
sys.path.insert(0, str(OVS / "rebuttal"))
from aggregate_benchmark import MODELS, load_model  # noqa: E402

NAMES = {"TM-large-S2": "TM-OVS-L (S2)", "TM-large": "TM-OVS-L", "TM-base": "TM-OVS-B", "TM-small": "TM-OVS-S"}
meta = pd.read_parquet(Path.home() / "repos/TerraMesh-Masks-Eval-fixed/test_metadata.parquet").set_index("file_id")
m = pd.DataFrame({NAMES.get(k, k): load_model(*v)["miou"] for k, v in MODELS.items()}) * 100
m = m.join(meta[["class_label", "group_name"]])
g = m.groupby("class_label")
lab = g.mean(numeric_only=True).round(1).join(g.size().rename("n")).join(g.group_name.agg(lambda s: s.mode()[0]))
out = {"labels": [{"l": l, "g": r.group_name, "n": int(r.n), "v": {k: r[k] for k in m.columns[:-2]}} for l, r in lab.iterrows()]}
p = Path(__file__).resolve().parents[1] / "data/radar.json"
p.write_text(json.dumps(out, separators=(",", ":")))
print(len(out["labels"]), "labels", p.stat().st_size // 1024, "KB")
print(lab.drop(columns=["group_name", "n"]).mean().round(1))
