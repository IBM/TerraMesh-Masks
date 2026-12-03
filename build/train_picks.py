"""Select training masks for the website and write grid/label/stat aggregates.

Run: <venv>/bin/python train_picks.py > out/train_picks.log 2>&1
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA = Path('/Users/blu/repos/TerraMind-OVS-Pretraining/data/TerraMesh')
OUT = Path(__file__).parent / 'out'
N_LABEL, N_CELL = 12, 6
rng = np.random.default_rng(0)

cat = ['class_label', 'source', 'country', 'continent', '__key__']
m = pd.read_parquet(DATA / 'masks_train_metadata.parquet',
                    columns=cat + ['mask_uid', 'sample_quality_mask'])
m[cat] = m[cat].astype('category')
m['mask_idx'] = m.mask_uid.str.rsplit('_', n=1).str[1].astype('int32')
print(f'masks: {len(m):,}  null label: {m.class_label.isna().sum()}  null country: {m.country.isna().sum()}  '
      f'null quality: {m.sample_quality_mask.isna().sum()}')

s = pd.read_parquet(DATA / 'terramesh_train_metadata.parquet',
                    columns=['tar', 'zarr', 'center_lon', 'center_lat', 'S2_time'])
s['key'] = s.zarr.str.removesuffix('.zarr.zip')
s = s.drop(columns='zarr').drop_duplicates('key').set_index('key')
print(f'terramesh samples: {len(s):,}  null lon/lat: {s.center_lon.isna().sum()}/{s.center_lat.isna().sum()}')

keys = m['__key__'].cat.categories
pos = s.index.get_indexer(keys)
print(f'mask keys: {len(keys):,}  keys not in terramesh: {(pos < 0).sum():,}')
code = m['__key__'].cat.codes.to_numpy()
mpos = pos[code]
ok = mpos >= 0
print(f'masks failing join: {(~ok).sum():,}')
lon = np.where(ok, s.center_lon.to_numpy()[mpos], np.nan)
lat = np.where(ok, s.center_lat.to_numpy()[mpos], np.nan)
m['cx'] = np.floor(lon)
m['cy'] = np.floor(lat)
m['rand'] = rng.random(len(m))
m['q'] = m.sample_quality_mask.fillna(-1)

# Per label: round-robin over countries (best mask per country first), then by quality.
m = m.sort_values(['q', 'rand'], ascending=[False, True])
m['r'] = m.groupby(['class_label', 'country'], observed=True, dropna=False).cumcount()
lab = m.sort_values(['class_label', 'r', 'q', 'rand'], ascending=[True, True, False, True])
lab = lab.groupby('class_label', observed=True).head(N_LABEL).index

# Per cell: round-robin over labels (best mask per label first) for maximal label diversity.
c = m[m.cx.notna()].copy()
c['r'] = c.groupby(['cx', 'cy', 'class_label'], observed=True).cumcount()
c = c.sort_values(['cx', 'cy', 'r', 'q', 'rand'], ascending=[True, True, True, False, True])
cell = c.groupby(['cx', 'cy']).head(N_CELL).index
del c

idx = lab.union(cell)
p = m.loc[idx].sort_index()
p['reason'] = np.where(p.index.isin(lab) & p.index.isin(cell), 'label,cell',
                       np.where(p.index.isin(lab), 'label', 'cell'))
syn = pq.read_table(DATA / 'masks_train_metadata.parquet', columns=['class_synonyms']).column(0)
p['synonyms'] = [ast.literal_eval(x) for x in syn.take(p.index.to_numpy()).to_pylist()]
del syn
k = s.loc[p['__key__'].astype(str)]
out = pd.DataFrame({
    'key': p['__key__'].astype(str).values, 'tar': k.tar.values, 'mask_uid': p.mask_uid.values,
    'mask_idx': p.mask_idx.values, 'label': p.class_label.astype(str).values, 'synonyms': p.synonyms.values,
    'source': p.source.astype(str).values, 'country': p.country.astype(object).values,
    'lat': k.center_lat.round(3).values, 'lon': k.center_lon.round(3).values,
    's2_time': k.S2_time.dt.strftime('%Y-%m-%d').values, 'reason': p.reason.values})
out.to_parquet(OUT / 'train_picks.parquet', index=False)
print(f'picks: {len(out):,} rows  {out.reason.value_counts().to_dict()}  '
      f'{(OUT / "train_picks.parquet").stat().st_size / 1e6:.1f} MB')

# Aggregates over all train masks.
g = m[m.cx.notna()].groupby(['cx', 'cy']).agg(n_samples=('__key__', 'nunique'), n_masks=('mask_idx', 'size'))
grid = [[int(x), int(y), int(a), int(b)] for (x, y), (a, b) in g.iterrows()]
(OUT / 'train_grid.json').write_text(json.dumps(grid, separators=(',', ':')))
print(f'grid cells: {len(grid):,}')

n = m.class_label.value_counts()
top = (m.groupby(['class_label', 'country'], observed=True).size().reset_index(name='c')
       .sort_values(['class_label', 'c'], ascending=[True, False]).groupby('class_label', observed=True)
       .head(3).groupby('class_label', observed=True).country.agg(lambda x: [str(v) for v in x]))
labels = [{'label': l, 'n': int(v), 'top_countries': top.get(l, [])} for l, v in n.items() if v > 0]
(OUT / 'train_labels.json').write_text(json.dumps(labels, ensure_ascii=False, separators=(',', ':')))

stats = {'n_train_masks': len(m), 'n_train_samples': int(m['__key__'].nunique()),
         'n_labels': int(m.class_label.nunique()), 'n_countries': int(m.country.nunique())}
(OUT / 'stats.json').write_text(json.dumps(stats, indent=1))
print(stats)
for f in ['train_grid.json', 'train_labels.json', 'stats.json']:
    print(f'{f}: {(OUT / f).stat().st_size / 1e3:.1f} kB')
