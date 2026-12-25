import os, sys, json, time, shutil, hashlib, subprocess
from pathlib import Path
import numpy as np, pandas as pd, torch

R=Path('/mnt/b-2/vila_plip_four_datasets_30ep_repeat_seed2023_20261225')
OLD=Path('/mnt/a-3/vila_conch_bracs_brca4_30ep')
LUNG=Path('/mnt/a-3/vila_tcga_conch_30ep')
CODE=R/'code'/'ViLa-MIL'; INPUT=R/'input'
cfg={
 'bracs3':('/mnt/a-3/plip/plip/image/bracs','/mnt/a-3/plip/plip/text/bracs3/bracs3_plip_text_features',535,3),
 'bracs7':('/mnt/a-3/plip/plip/image/bracs','/mnt/a-3/plip/plip/text/bracs/bracs7_plip_text_features',535,7),
 'brca4':('/mnt/a-3/brca4-plip/plip_features','/mnt/a-3/brca4-plip/text_features/brca_molecular_plip_text_features',517,4),
 'lung':('/mnt/a-3/plip/plip/image/tcga_lung','/mnt/a-3/plip/plip/text/tcga-lung/lung_plip_text_features',1016,2),
}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def update(name,**kw):
 p=R/'status'/f'{name}.json'; p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(dict(dataset=name,updated=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw),indent=2)); os.replace(tmp,p)
def prep():
 if CODE.exists(): raise RuntimeError('Fresh output directory already initialized; refuse to overwrite')
 shutil.copytree(OLD/'code'/'ViLa-MIL',CODE,ignore=shutil.ignore_patterns('__pycache__','.git'))
 for sub in ['dataset_csv','label_maps','splits','logs','results','status','manifests']: (R/('input/'+sub) if sub in ['dataset_csv','label_maps','splits'] else R/sub).mkdir(parents=True,exist_ok=True)
 for name,(root,text,n,nclass) in cfg.items():
  src=(LUNG/'input'/'dataset_csv'/'TCGA_Lung_subtyping.csv') if name=='lung' else (OLD/'input'/'dataset_csv'/f'{name}.csv')
  dst=INPUT/'dataset_csv'/f'{name}.csv'; shutil.copy2(src,dst)
  lab=INPUT/'label_maps'/f'{name}.json'
  if name=='lung': lab.write_text(json.dumps({'LUAD':0,'LUSC':1}))
  else: shutil.copy2(OLD/'input'/'label_maps'/f'{name}.json',lab)
  splits=(LUNG/'input'/'splits'/'task_tcga_lung_subtyping_100') if name=='lung' else OLD/'input'/'splits'/name
  shutil.copytree(splits,INPUT/'splits'/name)
  df=pd.read_csv(dst,dtype={'slide_id':str}); ids=set(df.slide_id)
  if len(ids)!=n or len(df)!=n: raise ValueError(f'{name}: expected {n} distinct slides')
  folds=[]
  for fold in range(5):
   s=pd.read_csv(INPUT/'splits'/name/f'splits_{fold}.csv',dtype=str).fillna(''); g={k:[x for x in s[k] if x] for k in ('train','val','test')}; sets=[set(v) for v in g.values()]
   if any(len(g[k])!=len(set(g[k])) for k in g) or any(sets[i]&sets[j] for i in range(3) for j in range(i)) or set.union(*sets)!=ids: raise ValueError(f'{name} fold {fold} split invalid')
   folds.append({k:len(v) for k,v in g.items()})
  for scale in (10,20):
   p=Path(root)/f'pt_files_{scale}x'; found={x.stem for x in p.glob('*.pt')}; missing=ids-found
   if missing: raise ValueError(f'{name} {scale}x missing {len(missing)}')
   t=Path(f'{text}_{scale}x.pt'); v=torch.load(t,map_location='cpu',weights_only=True)
   if tuple(v.shape)!=(nclass,512) or not torch.isfinite(v).all(): raise ValueError(f'Invalid text {t}')
   for sid in sorted(ids)[:3]:
    x=torch.load(p/f'{sid}.pt',map_location='cpu',weights_only=True); m=torch.load(Path(root)/'multi_zoom_map'/f'{sid}_map_info.pt',map_location='cpu',weights_only=False); coords=m['coords']; c=np.asarray(coords[scale] if scale in coords else coords[str(scale)])
    if x.ndim!=2 or x.shape[1]!=512 or c.shape!=(len(x),2) or not torch.isfinite(x).all(): raise ValueError(f'{name} {sid} {scale}x shape mismatch')
  manifest={'model':'ViLa-MIL architecture with PLIP image and text features','upstream_commit':'68a11cf0d5cf092dd980f0da1cb38ccac8747a82','dataset':name,'slides':n,'feature_root':root,'scale':'10x and 20x','text_files':{str(s):{'path':f'{text}_{s}x.pt','sha256':sha(f'{text}_{s}x.pt')} for s in (10,20)},'dataset_sha256':sha(dst),'split_sha256':{str(i):sha(INPUT/'splits'/name/f'splits_{i}.csv') for i in range(5)},'fold_sizes':folds,'training':{'folds':5,'epochs':30,'early_stopping':False,'seed':2023,'optimizer':'AdamW','lr':0.0002,'weight_decay':0.00001,'batch_size':1,'prototype_number':16},'coordinate_check':'sampled 3 slides per dataset and scale; all feature filenames checked','code_sha256':{str(p.relative_to(CODE)):sha(p) for p in CODE.rglob('*.py')}}
  (R/'manifests'/f'{name}.json').write_text(json.dumps(manifest,indent=2)); update(name,state='PREFLIGHT_PASSED')
def run():
 py=sys.executable
 for name,(root,text,n,nclass) in cfg.items():
  exp=f'{name.upper()}_VILA_PLIP_10X20_30EP'; out=R/'results'/f'{exp}_s2023'
  for fold in range(5):
   pred=out/f'split_{fold}_results.pkl'; ckpt=out/f's_{fold}_checkpoint.pt'
   if pred.exists() and ckpt.exists(): continue
   log=R/'logs'/f'{name}_fold{fold}.log'
   if log.exists(): update(name,state='STOPPED_EXISTING_LOG',fold=fold,log=str(log)); raise RuntimeError(f'refusing overwrite: {log}')
   argv=[py,str(CODE/'main.py'),'--data_root_dir',root,'--data_folder_s','pt_files_10x','--data_folder_l','pt_files_20x','--max_epochs','30','--lr','2e-4','--reg','1e-5','--opt','adamw','--seed','2023','--k','5','--k_start',str(fold),'--k_end',str(fold+1),'--split_dir',name,'--results_dir',str(R/'results'),'--exp_code',exp,'--model_type','ViLa_MIL','--mode','transformer','--bag_loss','ce','--input_dim','512','--external_text_features_s',f'{text}_10x.pt','--external_text_features_l',f'{text}_20x.pt','--prototype_number','16','--task',f'task_custom_{name}','--custom_dataset_csv',str(INPUT/'dataset_csv'/f'{name}.csv'),'--custom_label_map_json',str(INPUT/'label_maps'/f'{name}.json')]
   update(name,state='TRAINING',fold=fold,log=str(log),command=argv)
   with log.open('x') as f: rc=subprocess.run(argv,cwd=INPUT,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUNBUFFERED':'1'}).returncode
   if rc or not pred.exists() or not ckpt.exists(): update(name,state='FAILED',fold=fold,returncode=rc,log=str(log),prediction=pred.exists(),checkpoint=ckpt.exists()); return
   update(name,state='FOLD_COMPLETED',fold=fold,log=str(log),result=str(out))
  update(name,state='ALL_FOLDS_COMPLETED',result=str(out))
if __name__=='__main__':
 if sys.argv[1]=='prepare': prep()
 elif sys.argv[1]=='run': run()
