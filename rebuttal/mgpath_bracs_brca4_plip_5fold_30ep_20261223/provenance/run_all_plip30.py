from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
ROOT=Path('/mnt/b-2/mgpath_bracs_plip_5fold_30ep')
PY='/root/miniconda3/envs/reg/bin/python'
DATASETS=['BRACS3','BRACS7','BRCA4']
status=ROOT/'run_all_status.json'
def write(state,**kw):
 d={'state':state,'updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'datasets':DATASETS,**kw}; p=status.with_suffix('.tmp'); p.write_text(json.dumps(d,indent=2)); os.replace(p,status)
write('RUNNING',current_dataset=DATASETS[0])
for name in DATASETS:
 write('RUNNING',current_dataset=name)
 env=os.environ.copy(); env['MG_DATASET']=name; env['MG_FOLD_START']='0'
 log=ROOT/'logs'/(name.lower()+'_controller.log')
 with log.open('w',encoding='utf-8') as f: proc=subprocess.run([PY,str(ROOT/'run_dataset30.py')],env=env,stdout=f,stderr=subprocess.STDOUT)
 if proc.returncode:
  write('FAILED',current_dataset=name,returncode=proc.returncode,log=str(log)); raise SystemExit(proc.returncode)
 write('DATASET_FINISHED',last_completed_dataset=name,log=str(log))
write('ALL_DATASETS_FINISHED',completed=DATASETS)
