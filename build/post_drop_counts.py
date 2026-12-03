"""Recount data/train/{labels,grid}.json and the `n` of data/vocab.json on the train split after the leakage
drop (only mask samples still in TerraMesh train). Point positions in vocab.json are kept.

  <ovs-venv>/bin/python build/post_drop_counts.py 2>&1 | tee build/out/post_drop_counts.log
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent.parent
m = pd.read_parquet('/Users/blu/repos/IBM-TerraMesh-Masks/data/TerraMesh/train_metadata.parquet', columns=['__key__', 'class_label', 'country'])
s = pd.read_parquet('/Users/blu/repos/TerraMeshERA5/data/TerraMesh/train_metadata.parquet', columns=['zarr', 'center_lon', 'center_lat'])
s = s.assign(key=s.zarr.str.removesuffix('.zarr.zip')).drop_duplicates('key').set_index('key')
m = m[m.__key__.isin(s.index) & (m.class_label.fillna('') != '')]
print(f'masks {len(m):,}  samples {m.__key__.nunique():,}  labels {m.class_label.nunique():,}')

n = m.class_label.value_counts()
top = m.groupby(['class_label', 'country']).size().sort_values(ascending=False).groupby(level=0).head(3)
top = top.reset_index().groupby('class_label', sort=False).country.agg(list)
(ROOT / 'data/train/labels.json').write_text(json.dumps(
    [{'label': l, 'n': int(v), 'top_countries': top.get(l, [])} for l, v in n.items()], ensure_ascii=False, separators=(',', ':')))

xy = s.loc[m.__key__, ['center_lon', 'center_lat']].to_numpy()
g = pd.DataFrame({'cx': np.floor(xy[:, 0]).astype(int), 'cy': np.floor(xy[:, 1]).astype(int), 'k': m.__key__.values})
g = g.groupby(['cx', 'cy']).agg(a=('k', 'nunique'), b=('k', 'size'))
(ROOT / 'data/train/grid.json').write_text(json.dumps([[int(x), int(y), int(a), int(b)] for (x, y), (a, b) in g.iterrows()], separators=(',', ':')))
print(f'grid cells {len(g):,}  samples {g.a.sum():,}  masks {g.b.sum():,}')

v = json.loads((ROOT / 'data/vocab.json').read_text())
for p in v['points']:
    p['n'] = int(n.get(p['l'], 0))
(ROOT / 'data/vocab.json').write_text(json.dumps(v, ensure_ascii=False, separators=(',', ':')))
print('vocab points', len(v['points']), 'now below 10 masks', sum(0 < p['n'] < 10 for p in v['points']), 'zero', sum(p['n'] == 0 and not p['g'] for p in v['points']))
