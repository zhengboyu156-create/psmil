"""Summarize tensor shapes for the fixed fold-0 test set, without saving slide IDs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

p=argparse.ArgumentParser()
p.add_argument('--splits',required=True)
p.add_argument('--features',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
ids=pd.read_csv(a.splits,dtype=str)['test'].dropna().tolist()
assert len(ids)==len(set(ids))==107
out={'dataset':'BRCA4 PLIP','fold':0,'set':'test','slides':len(ids),'scales':{}}
for scale in (5,10,20):
 counts=[]
 for sid in ids:
  t=torch.load(Path(a.features)/f'pt_files_{scale}x'/f'{sid}.pt',map_location='cpu',weights_only=True,mmap=True)
  assert isinstance(t,torch.Tensor) and t.ndim==2 and t.shape[1]==512
  counts.append(t.shape[0])
 out['scales'][f'{scale}x']={'n':len(counts),'median':float(np.median(counts)),'p90':float(np.percentile(counts,90)),'max':int(max(counts)),'total':int(sum(counts))}
 print(scale,out['scales'][f'{scale}x'],flush=True)
Path(a.output).write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
