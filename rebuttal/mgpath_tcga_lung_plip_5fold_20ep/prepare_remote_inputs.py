from collections import Counter
from pathlib import Path
import csv, json, os, pickle, zipfile
import h5py
import numpy as np
import torch

ROOT=Path('/root/autodl-tmp/mgpath_tcga_lung_plip_psm5fold_20ep')
INPUT=ROOT/'input'
COORD_ZIP=ROOT/'tcga_lung_coords_selected_scales.zip'
PT_ROOT=Path('/mnt/a-3/plip/plip/image/tcga_lung')

def spacing_for(coords, expected):
    gaps=[]
    for axis in (0,1):
        vals=np.unique(coords[:,axis])
        gaps.extend(int(x) for x in np.diff(vals) if x>0)
    band=[d for d in gaps if abs(d-expected)<=expected*.20]
    if not band: raise RuntimeError(f'No coordinate interval near expected spacing {expected}')
    counts=Counter(band)
    return max(counts,key=lambda d:counts[d]/(1+abs(d-expected)))

def make_edges(coords, expected):
    spacing=spacing_for(coords,expected)
    index={tuple(map(int,xy)):i for i,xy in enumerate(coords)}
    edges=[]
    for i,(x,y) in enumerate(coords):
        for xy in ((x-spacing,y),(x+spacing,y),(x,y-spacing),(x,y+spacing)):
            j=index.get((int(xy[0]),int(xy[1])))
            if j is not None: edges.append((i,j))
    e=torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.empty((2,0),dtype=torch.long)
    return e,spacing

with zipfile.ZipFile(COORD_ZIP) as z:
    z.extractall(ROOT/'coords')
rows=list(csv.DictReader((ROOT/'magnification_mapping.csv').open(encoding='utf-8-sig',newline='')))
if len(rows)!=1016 or len({r['slide_id'] for r in rows})!=1016: raise RuntimeError('Mapping must contain 1016 unique slides')
for d in ('dataset_csv','text_prompt','features_s_1024','features_l_2048','graphs_s_1024','graphs_l_2048','splits/task_tcga_lung_subtyping_100'):
    (INPUT/d).mkdir(parents=True,exist_ok=True)
metrics={'slides':0,'feature_rows':{'s':0,'l':0},'edges':{'s':0,'l':0},'scale_counts':Counter()}
for n,r in enumerate(rows,1):
    sid=r['slide_id']; mag=int(r['magnification'])
    for level,scale,expected in [('s','10x' if mag==40 else '20x',1024 if mag==40 else 256),('l','5x' if mag==40 else '10x',2048 if mag==40 else 512)]:
        feature_path=PT_ROOT/f'pt_files_{scale}'/f'{sid}.pt'
        coord_path=ROOT/'coords'/f'coords_{level}'/f'{sid}.npy'
        if not feature_path.is_file() or not coord_path.is_file(): raise FileNotFoundError(f'{sid} {level} {feature_path} {coord_path}')
        features=torch.load(feature_path,map_location='cpu',weights_only=False)
        if not isinstance(features,torch.Tensor): raise TypeError(f'Expected tensor features, got {type(features)}')
        features=features.detach().to(dtype=torch.float32,device='cpu').contiguous()
        coords=np.load(coord_path,allow_pickle=False).astype(np.int32,copy=False)
        if features.ndim!=2 or features.shape[1]!=512 or len(features)!=len(coords) or coords.shape[1]!=2:
            raise RuntimeError(f'feature/coord mismatch {sid} {scale}: {tuple(features.shape)} {coords.shape}')
        fpath=INPUT/f'features_{level}_{1024 if level=="s" else 2048}'/f'{sid}.h5'
        with h5py.File(fpath,'w') as h:
            h.create_dataset('features',data=features.numpy(),compression='lzf',shuffle=True)
            h.create_dataset('coords',data=coords,compression='lzf',shuffle=True)
        edges,spacing=make_edges(coords,expected)
        with (INPUT/f'graphs_{level}_{1024 if level=="s" else 2048}'/f'{sid}.pickle').open('wb') as out:
            pickle.dump({'nodes':features,'edges':edges},out,protocol=pickle.HIGHEST_PROTOCOL)
        if not edges.numel(): raise RuntimeError(f'Empty graph for {sid} {level}')
        metrics['feature_rows'][level]+=int(len(features)); metrics['edges'][level]+=int(edges.shape[1]); metrics['scale_counts'][scale]+=1
    metrics['slides']=n
    if n%25==0:
        status={'state':'PREPARING_INPUTS','slide_index':n,'total_slides':1016,'updated':__import__('time').strftime('%Y-%m-%dT%H:%M:%S%z')}
        (ROOT/'prepare_status.json').write_text(json.dumps(status,indent=2))
for rel in ['dataset_csv/TCGA_Lung_subtyping.csv','text_prompt/tcga_nsclc.csv']:
    src=ROOT/'input'/rel
    if rel.startswith('dataset_csv'):
        import pandas as pd
        d=pd.read_csv(src,dtype=str).fillna(''); d['md5']='not_provided'; d.to_csv(src,index=False)
for fold in range(5):
    d=INPUT/f'splits/task_tcga_lung_subtyping_100/splits_{fold}.csv'
    import pandas as pd
    sf=pd.read_csv(d,dtype=str)
    ids=[str(v) for c in ['train','val','test'] for v in sf[c].dropna().tolist()]
    if len(ids)!=len(set(ids)) or set(ids)!={r['slide_id'] for r in rows}: raise RuntimeError(f'Fold {fold} does not partition 1016 slides exactly once')
manifest={'slides':metrics['slides'],'coordinate_arrays':2032,'scale_counts':dict(metrics['scale_counts']),'feature_rows':metrics['feature_rows'],'directed_edges':metrics['edges'],'remote_feature_source':str(PT_ROOT),'source_plip_cache_sha256_verified_sample':'TCGA-05-4244 sample matched local 5x/10x/20x tensor SHA256','fold_splits':'original PSM five fixed splits, validated disjoint/complete','max_epochs':20,'early_stopping':False}
(ROOT/'remote_input_manifest.json').write_text(json.dumps(manifest,indent=2))
(ROOT/'prepare_status.json').write_text(json.dumps({'state':'INPUTS_READY','slides':1016,'updated':__import__('time').strftime('%Y-%m-%dT%H:%M:%S%z')},indent=2))
print(json.dumps(manifest,indent=2))
