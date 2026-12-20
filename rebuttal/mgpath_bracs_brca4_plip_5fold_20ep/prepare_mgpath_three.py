from pathlib import Path
from collections import Counter
import csv, hashlib, json, os, pickle, time, glob
import h5py, numpy as np, pandas as pd, torch
ROOT=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep'); INPUT=ROOT/'input'; ASSETS=ROOT/'input_assets'
BRACS=Path('/mnt/a-3/plip/plip/image/bracs'); BRCA=Path('/mnt/a-3/brca4-plip/plip_features')

def edges(coords, expected):
    gaps=[]
    for ax in (0,1): gaps.extend(int(v) for v in np.diff(np.unique(coords[:,ax])) if v>0)
    band=[v for v in gaps if abs(v-expected)<=expected*.2]
    if not band: raise RuntimeError(f'no patch spacing near {expected}')
    counts=Counter(band); spacing=max(counts,key=lambda v:counts[v]/(1+abs(v-expected)))
    idx={tuple(map(int,xy)):i for i,xy in enumerate(coords)}; ee=[]
    for i,(x,y) in enumerate(coords):
        for xy in ((x-spacing,y),(x+spacing,y),(x,y-spacing),(x,y+spacing)):
            j=idx.get((int(xy[0]),int(xy[1])))
            if j is not None: ee.append((i,j))
    if not ee: raise RuntimeError('empty spatial graph')
    return torch.tensor(ee,dtype=torch.long).t().contiguous(),spacing

def write_scale(outbase, src, slide_ids, scale_key, expected):
    fdir=outbase/f'features_{scale_key}'; gdir=outbase/f'graphs_{scale_key}';fdir.mkdir(parents=True,exist_ok=True);gdir.mkdir(parents=True,exist_ok=True)
    n_nodes=n_edges=0; spacings=Counter()
    for ii,sid in enumerate(slide_ids,1):
        fp=src/f'pt_files_{"10x" if scale_key=="s_1024" else "5x"}'/f'{sid}.pt'
        mp=src/'multi_zoom_map'/f'{sid}_map_info.pt'
        if not fp.is_file() or not mp.is_file(): raise FileNotFoundError(f'{sid} missing features/map {fp} {mp}')
        feat=torch.load(fp,map_location='cpu',weights_only=False)
        mi=torch.load(mp,map_location='cpu',weights_only=False); coords=np.asarray(mi['coords'][10 if scale_key=='s_1024' else 5],dtype=np.int32)
        feat=feat.detach().to(dtype=torch.float32,device='cpu').contiguous()
        if feat.ndim!=2 or feat.shape[1]!=512 or len(feat)!=len(coords): raise RuntimeError(f'{sid} feature-coordinate mismatch {feat.shape}/{coords.shape}')
        with h5py.File(fdir/f'{sid}.h5','w') as hf:
            hf.create_dataset('features',data=feat.numpy(),compression='lzf',shuffle=True)
            hf.create_dataset('coords',data=coords,compression='lzf',shuffle=True)
        ee,spacing=edges(coords,expected)
        with open(gdir/f'{sid}.pickle','wb') as f: pickle.dump({'nodes':feat,'edges':ee},f,protocol=pickle.HIGHEST_PROTOCOL)
        n_nodes+=len(feat);n_edges+=ee.shape[1];spacings[str(spacing)]+=1
        if ii%100==0: print('prepared',src.name,scale_key,ii,'/',len(slide_ids),flush=True)
    return {'slides':len(slide_ids),'nodes':n_nodes,'directed_edges':n_edges,'spacing_counts':dict(spacings)}

def save_splits(ds,task,ids):
    src=ASSETS/'splits'/ds; dest=INPUT/'splits'/f'{task}_100';dest.mkdir(parents=True,exist_ok=True)
    all_ids=set(ids); sizes=[]
    for fold in range(5):
        x=pd.read_csv(src/f'split_{fold}.csv',dtype=str).drop(columns=['Unnamed: 0'],errors='ignore')
        for c in ['train','val','test']: x[c]=x[c].replace('',np.nan)
        vals={c:[str(v) for v in x[c].dropna().tolist()] for c in ['train','val','test']}
        flat=sum(vals.values(),[])
        if len(flat)!=len(set(flat)) or set(flat)!=all_ids: raise RuntimeError(f'{ds} fold {fold} not exact partition: {len(flat)} {len(set(flat))} {len(set(flat)^all_ids)}')
        pd.DataFrame({c:pd.Series(vals[c]) for c in ['train','val','test']}).to_csv(dest/f'splits_{fold}.csv',index=False)
        sizes.append({k:len(v) for k,v in vals.items()})
    return sizes

def write_dataset(name, rows):
    dest=INPUT/'dataset_csv'/f'{name}.csv';dest.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=['id','filename','md5','case_id','label','slide_id']).to_csv(dest,index=False)
    return dest

def prompts_bracs(ds):
    d=json.load(open(ASSETS/'prompts'/f'{ds.lower()}_plip_prompts.json',encoding='utf-8-sig'))
    order=d['class_order']; pp=d['prompts']['5x']; vals=[pp[k][0] if isinstance(pp[k],list) else pp[k] for k in order]
    dest=INPUT/'text_prompt'/f'{ds.lower()}_plip_5x.csv';dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);[w.writerow([v]) for v in vals]
    return str(dest),order

ROOT.mkdir(parents=True,exist_ok=True); INPUT.mkdir(exist_ok=True)
# BRACS feature inputs are shared across the BRACS3 and BRACS7 task labels.
master=pd.read_csv('/mnt/b-2/bracs3_seed_screen_extra_fold3_seed3106/bundle/dataset/bracs3_master.csv',dtype={'slide_id':str})
ids=master.slide_id.tolist()
if len(ids)!=535 or len(set(ids))!=535: raise RuntimeError('BRACS master must contain 535 unique slides')
bracs_base=INPUT/'bracs_shared'; maps={}
maps['BRACS10x']=write_scale(bracs_base,BRACS,ids,'s_1024',1024)
maps['BRACS5x']=write_scale(bracs_base,BRACS,ids,'l_2048',2048)
for ds,task,nclasses,labcol in [('BRACS7','task_bracs7',7,'label'),('BRACS3','task_bracs3',3,'label_3class')]:
    df=master[['slide_id','case_id',labcol]].copy(); label_names={0:'Benign',1:'Atypia',2:'Malignant'} if ds=='BRACS3' else {0:'N',1:'PB',2:'UDH',3:'FEA',4:'ADH',5:'DCIS',6:'IC'}
    rows=[]
    for r in df.itertuples(index=False):
        label=label_names[int(getattr(r,labcol))];sid=str(r.slide_id);rows.append([sid,sid,'na',str(r.case_id),label,sid])
    write_dataset(ds,rows); split_sizes=save_splits(ds,task,ids); prompt_path,order=prompts_bracs(ds)
    maps[ds]={'slides':len(rows),'classes':nclasses,'split_sizes':split_sizes,'prompt_file':prompt_path,'prompt_order':order}
# BRCA4: existing PAM50 PLIP embeddings, coordinate map and shared study splits.
brca_csv=glob.glob('/mnt/a-3/brca4-plip/**/BRCA_Molecular_PAM50_4class.csv',recursive=True)[0]
b=pd.read_csv(brca_csv,dtype={'slide_id':str,'case_id':str}); bids=b.slide_id.tolist()
if len(bids)!=517 or len(set(bids))!=517: raise RuntimeError('BRCA4 manifest must contain 517 unique slides')
brca_base=INPUT/'brca4_shared'; maps['BRCA4_10x']=write_scale(brca_base,BRCA,bids,'s_1024',1024);maps['BRCA4_5x']=write_scale(brca_base,BRCA,bids,'l_2048',2048)
lab={0:'LumA',1:'LumB',2:'Basal',3:'HER2'}
rows=[[r.slide_id,r.slide_id,'na',r.case_id,lab[int(r.label)],r.slide_id] for r in b.itertuples(index=False)]
write_dataset('BRCA4',rows); brca_splits=save_splits('BRCA4','task_tcga_brca_pam50',bids)
prompt_json=json.load(open('/mnt/a-3/brca4-plip/prompt_json/brca_molecular_prompts.json',encoding='utf-8-sig')); po=prompt_json['class_order']; p5=prompt_json['prompts']['5x']; pvals=[p5[k][0] for k in po]
pdest=INPUT/'text_prompt'/'brca4_plip_5x.csv';pdest.parent.mkdir(parents=True,exist_ok=True)
with pdest.open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);[w.writerow([v]) for v in pvals]
maps['BRCA4']={'slides':len(rows),'classes':4,'split_sizes':brca_splits,'prompt_file':str(pdest),'prompt_order':po}
# Shared model files/source remain under the prior verified TCGA input tree; no weights are copied.
source_root=Path('/mnt/b-2/mgpath_tcga_lung_plip_psm5fold_20ep')
(ROOT/'hf_home').symlink_to(source_root/'hf_home',target_is_directory=True) if not (ROOT/'hf_home').exists() else None
(ROOT/'pydeps').symlink_to(source_root/'pydeps',target_is_directory=True) if not (ROOT/'pydeps').exists() else None
(ROOT/'third_party').mkdir(exist_ok=True)
if not (ROOT/'third_party/MGPATH').exists(): (ROOT/'third_party/MGPATH').symlink_to(source_root/'third_party/MGPATH',target_is_directory=True)
manifest={'generated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'encoder':'vinid/plip 512d cached features','feature_scales':{'small':'10x','large':'5x'},'max_epochs':20,'early_stopping':False,'seed':2023,'fixed_splits':'study shared-CONCH-PLIP five splits','datasets':maps}
(ROOT/'input_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
print(json.dumps(manifest,indent=2,ensure_ascii=False))
