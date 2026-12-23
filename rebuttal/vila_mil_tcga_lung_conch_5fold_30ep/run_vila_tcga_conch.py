from __future__ import annotations
import os, runpy, sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT=Path('/mnt/a-3/vila_tcga_conch_30ep')
PREP=ROOT/'input'; CODE=ROOT/'code'/'ViLa-MIL'; PT=Path('/mnt/a-3/1/pt'); TEXT=PREP/'text'
ids=set(pd.read_csv(PREP/'dataset_csv'/'TCGA_Lung_subtyping.csv',dtype={'slide_id':str}).slide_id)
if len(ids)!=1016: raise RuntimeError(f'expected 1016 ids, got {len(ids)}')
for scale in (10,20):
 folder=PT/f'pt_files_{scale}x'; found={x.stem for x in folder.glob('*.pt')}
 if not ids.issubset(found): raise RuntimeError(f'{scale}x missing {len(ids-found)} target tensors')
for sid in sorted(ids)[:3]:
 info=torch.load(PT/'multi_zoom_map'/f'{sid}_map_info.pt',map_location='cpu',weights_only=False)
 for scale in (10,20):
  x=torch.load(PT/f'pt_files_{scale}x'/f'{sid}.pt',map_location='cpu',weights_only=True)
  c=np.asarray(info['coords'][scale])
  if x.ndim!=2 or x.shape[1]!=512 or c.shape!=(x.shape[0],2) or not torch.isfinite(x).all(): raise RuntimeError(f'bad {scale}x asset {sid}: {tuple(x.shape)}, {c.shape}')
for scale in ('10x','20x'):
 t=torch.load(TEXT/f'lung_conch_text_features_{scale}.pt',map_location='cpu',weights_only=True)
 if tuple(t.shape)!=(2,512) or not torch.isfinite(t).all(): raise RuntimeError(f'bad {scale} text vectors')
argv=[str(CODE/'main.py'),'--data_root_dir',str(PT),'--data_folder_s','pt_files_10x','--data_folder_l','pt_files_20x','--max_epochs','30','--lr','2e-4','--reg','1e-5','--opt','adamw','--seed','2023','--k','5','--split_dir','task_tcga_lung_subtyping_100','--results_dir',str(ROOT/'results'),'--exp_code','TCGA_LUNG_VILA_CONCH_10X20_30EP','--model_type','ViLa_MIL','--mode','transformer','--bag_loss','ce','--input_dim','512','--external_text_features_s',str(TEXT/'lung_conch_text_features_10x.pt'),'--external_text_features_l',str(TEXT/'lung_conch_text_features_20x.pt'),'--prototype_number','16','--task','task_tcga_lung_subtyping']
sys.path.insert(0,str(CODE)); sys.argv=argv; os.chdir(PREP)
print(json.dumps({'model':'ViLa-MIL architecture + CONCH 10x/20x','dataset':'TCGA-Lung 1016 slides','folds':5,'seed':2023,'max_epochs':30,'early_stopping':False,'optimizer':'AdamW','lr':2e-4,'weight_decay':1e-5,'batch_size':1,'torch':torch.__version__,'cuda':torch.version.cuda,'feature_backend':'direct original .pt tensors + matching multi_zoom_map coords'},indent=2),flush=True)
runpy.run_path(str(CODE/'main.py'),run_name='__main__')
