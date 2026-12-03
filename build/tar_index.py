"""Byte offsets of picked samples in one modality's tar shards (stdlib only, header reads only).
Scans every shard: the `tar` column of the metadata is stale for many keys, so the shard is taken from the scan.

  python3 tar_index.py picks_keys.csv hf_sizes.json SHARD_DIR SUFFIX out.csv
picks_keys.csv: tar,key · hf_sizes.json: {tar: size} from the HF API · SUFFIX: .zarr.zip or .npy
out.csv: tar,key,offset,size. offset = TarInfo.offset_data (members have PAX headers, so data != header + 512).
"""
import csv, json, os, sys, tarfile
from concurrent.futures import ProcessPoolExecutor

keys_csv, sizes_json, shard_dir, suffix, out_csv = sys.argv[1:6]


keys = {r["key"] for r in csv.DictReader(open(keys_csv))}


def shard(tar):
    with tarfile.open(os.path.join(shard_dir, tar), "r:") as tf:
        return [(tar, m.name[:-len(suffix)], m.offset_data, m.size) for m in tf
                if m.name.endswith(suffix) and m.name[:-len(suffix)] in keys]


hf = json.load(open(sizes_json))
bad = [t for t in hf if os.path.getsize(os.path.join(shard_dir, t)) != hf[t]]
assert not bad, f"{len(bad)} shards differ in size from HF, e.g. {bad[:3]}"

rows = []
with ProcessPoolExecutor(2) as ex:
    for i, res in enumerate(ex.map(shard, sorted(hf))):
        rows += res
        if i % 100 == 0: print(f"{i}/{len(hf)} shards, {len(rows)} rows", flush=True)
missing = len(keys) - len({r[1] for r in rows})
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["tar", "key", "offset", "size"]); w.writerows(rows)
print(f"done: {len(rows)} rows, {missing} keys not found")
