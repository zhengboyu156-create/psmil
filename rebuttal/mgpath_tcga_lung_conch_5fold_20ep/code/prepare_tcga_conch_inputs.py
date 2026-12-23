from __future__ import annotations

import csv
import hashlib
import json
import os
import pickle
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/mnt/a-3/mgpath_conch_tcga_20ep')
SOURCE = Path('/mnt/a-3/1')
INPUT = ROOT / 'input'
MAP_CSV = ROOT / 'magnification_mapping.csv'
MANIFEST_CSV = SOURCE / 'tcga-split/TCGA_Lung_available_1016.csv'

def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def get_scale(mapping, scale):
    wanted = str(scale).removesuffix('x')
    return next(v for k, v in mapping.items() if str(k).removesuffix('x') == wanted)

rows = read_csv(MANIFEST_CSV)
if len(rows) != 1016 or len({r['slide_id'] for r in rows}) != 1016:
    raise RuntimeError(f'Expected 1016 unique manifest rows, got {len(rows)}')
labels = {r['slide_id']: int(r['label']) for r in rows}
label_names = {int(r['label']): r['label_name'] for r in rows}
if label_names != {0: 'LUAD', 1: 'LUSC'}:
    raise RuntimeError(f'Unexpected label mapping: {label_names}')
mag_rows = read_csv(MAP_CSV)
mag_by_id = {r['slide_id']: int(r['magnification']) for r in mag_rows}
if set(mag_by_id) != set(labels) or set(mag_by_id.values()) - {20, 40}:
    raise RuntimeError('Magnification map does not cover exactly the 1016 TCGA slides with 20x/40x values')

folders = [INPUT / x for x in ('features_s_1024', 'features_l_2048', 'graphs_s_1024', 'graphs_l_2048')]
for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)

def make_graph(coords, patch_size):
    coords = np.asarray(coords, dtype=np.int64)
    coord_index = {tuple(map(int, xy)): i for i, xy in enumerate(coords)}
    edges = []
    for i, (x, y) in enumerate(coords):
        x, y = int(x), int(y)
        for neighbor in ((x-patch_size,y),(x+patch_size,y),(x,y-patch_size),(x,y+patch_size)):
            j = coord_index.get(neighbor)
            if j is not None:
                edges.append((i,j))
    return torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2,0), dtype=torch.long)

selected_counts = Counter()
graph_stats = {'s': [], 'l': []}
for index, row in enumerate(rows, 1):
    sid = row['slide_id']
    mag = mag_by_id[sid]
    # Preserve the verified MGPATH granularity mapping from the PSM PLIP run.
    scale_s, expected_s = ('10x', 1024) if mag == 40 else ('20x', 256)
    scale_l, expected_l = ('5x', 2048) if mag == 40 else ('10x', 512)
    for scale, expected, feat_dir, graph_dir, level in (
        (scale_s, expected_s, folders[0], folders[2], 's'),
        (scale_l, expected_l, folders[1], folders[3], 'l'),
    ):
        feat_path = SOURCE / f'pt/pt_files_{scale}' / f'{sid}.pt'
        map_path = SOURCE / f'pt/multi_zoom_map/{sid}_map_info.pt'
        if not feat_path.is_file() or not map_path.is_file():
            raise FileNotFoundError(f'Missing source feature/map for {sid} {scale}')
        features = torch.load(feat_path, map_location='cpu', weights_only=False).float().contiguous()
        info = torch.load(map_path, map_location='cpu', weights_only=False)
        coords = np.asarray(get_scale(info['coords'], scale), dtype=np.int64)
        attrs = get_scale(info['patch_attrs'], scale)
        if features.ndim != 2 or features.shape[1] != 512 or len(features) != len(coords):
            raise RuntimeError(f'{sid} {scale}: bad feature/coord shapes {tuple(features.shape)} {coords.shape}')
        downsample = attrs.get('downsample', (1,1))
        patch_size = int(round(float(attrs['patch_size']) * float(downsample[0])))
        if patch_size <= 0:
            raise RuntimeError(f'{sid} {scale}: invalid patch spacing {patch_size}')
        # Point the MGPATH input directory at the existing remote tensor cache.
        # The loader adapter reads these tensors directly, avoiding a second copy.
        out_pt = feat_dir / f'{sid}.pt'
        if os.path.lexists(out_pt):
            out_pt.unlink()
        out_pt.symlink_to(feat_path)
        edges = make_graph(coords, patch_size)
        with (graph_dir / f'{sid}.pickle').open('wb') as f:
            pickle.dump({'edges': edges}, f, protocol=pickle.HIGHEST_PROTOCOL)
        selected_counts[scale] += 1
        graph_stats[level].append((len(features), int(edges.shape[1])))
    if index % 100 == 0 or index == len(rows):
        print(f'prepared {index}/{len(rows)} slides', flush=True)

# Build dataset metadata expected by MGPATH's Generic_WSI_Classification_Dataset.
dataset_dir = INPUT / 'dataset_csv'
dataset_dir.mkdir(parents=True, exist_ok=True)
with (dataset_dir / 'TCGA_Lung_subtyping.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['id','filename','md5','case_id','label','slide_id'])
    writer.writeheader()
    for r in rows:
        sid = r['slide_id']
        writer.writerow({'id':sid,'filename':sid,'md5':'not_provided','case_id':r['case_id'],'label':label_names[int(r['label'])],'slide_id':sid})

# Stage exact five fixed splits and verify their partition membership.
split_root = INPUT / 'splits/task_tcga_lung_conch_100'
split_root.mkdir(parents=True, exist_ok=True)
split_sizes = {}
for fold in range(5):
    src = SOURCE / f'tcga-split/splits_{fold}.csv'
    split = read_csv(src)
    vals = {k:[r[k] for r in split if r.get(k)] for k in ('train','val','test')}
    flat = sum(vals.values(), [])
    if len(flat) != len(set(flat)) or set(flat) != set(labels):
        raise RuntimeError(f'Fold {fold} does not partition the exact 1016 manifest slides')
    with (split_root / f'splits_{fold}.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['train','val','test']); w.writeheader()
        for i in range(max(map(len, vals.values()))):
            w.writerow({c: vals[c][i] if i < len(vals[c]) else '' for c in vals})
    split_sizes[str(fold)] = {c:len(vals[c]) for c in vals}

# MGPATH CONCH consumes fixed class prototypes. Use the normalized mean across
# the available per-magnification prototypes for mixed-magnification TCGA slides.
text_dir = SOURCE / 'text_feature'
text_vectors = [torch.load(text_dir / f'lung_conch_text_features_{m}x.pt', map_location='cpu', weights_only=False).float() for m in (5,10,20)]
if any(tuple(t.shape)!=(2,512) for t in text_vectors):
    raise RuntimeError(f'Unexpected CONCH text feature shapes: {[tuple(t.shape) for t in text_vectors]}')
generic_text = F.normalize(torch.stack(text_vectors, dim=0).mean(dim=0), dim=1)
out_text = INPUT / 'text_features/lung_conch_text_features_mean_5_10_20x.pt'
out_text.parent.mkdir(parents=True, exist_ok=True)
torch.save(generic_text, out_text)

manifest = {
  'dataset':'TCGA-Lung PSM 1016', 'slides':len(rows), 'labels':label_names,
  'feature_source':'remote existing CONCH 512-d feature caches under /mnt/a-3/1/pt',
  'feature_coverage':{'5x':1016,'10x':1016,'20x':1016},
  'scale_mapping':'MGPATH 1024 level uses 10x for source 40x and 20x for source 20x; MGPATH 2048 level uses 5x for source 40x and 10x for source 20x, following the existing PSM TCGA PLIP comparison mapping',
  'magnification_map_sha256':hashlib.sha256(MAP_CSV.read_bytes()).hexdigest(),
  'graph_construction':'four-neighbor coordinate graph using same-slide MGPATH patch_attrs patch_size and downsample; graph pickle stores edge index only and loader reuses the feature tensor as graph nodes',
  'storage_policy':'input feature paths are symlinks to existing remote .pt files; no dense CONCH features or WSI were copied',
  'text_features':'classwise normalized mean of the existing remote 5x, 10x and 20x lung CONCH text features, used identically at both model branches',
  'splits':split_sizes, 'selected_scale_counts':dict(selected_counts),
  'graph_stats':{k:{'slides':len(v),'nodes_total':sum(x[0] for x in v),'edges_total':sum(x[1] for x in v)} for k,v in graph_stats.items()},
  'status':'INPUTS_STAGED'
}
(ROOT/'input_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(manifest,indent=2),flush=True)
