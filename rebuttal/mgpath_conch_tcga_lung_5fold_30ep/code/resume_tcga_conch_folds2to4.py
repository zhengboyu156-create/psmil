from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
ROOT=Path('/mnt/a-3/mgpath_conch_tcga_30ep'); CODE=ROOT/'code'; INPUT=ROOT/'input'; PYTHON=Path('/root/miniconda3/envs/reg/bin/python'); RUNNER=CODE/'run_mgpath_conch_tcga_adapter.py'; STATUS=ROOT/'run_status.json'
def update(state, **details):
 obj={'state':state,'updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'max_epochs':30,'early_stopping':False,'seed':2023,**details}
 tmp=STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); os.replace(tmp,STATUS)
text_file=INPUT/'text_features/lung_conch_text_features_mean_5_10_20x.pt'
prompt_csv=Path('/mnt/a-3/mgpath_conch_30ep/code/third_party/MGPATH/src/text_prompt/tcga_nsclc.csv')
env=os.environ.copy(); env.update({'PYTHONPATH':'/mnt/a-3/mgpath_conch_30ep/site-packages','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1','MGPATH_CONCH_TEXT_LOW':str(text_file),'MGPATH_CONCH_TEXT_HIGH':str(text_file)})
results=ROOT/'results'; logs=ROOT/'logs'
base=[str(PYTHON),str(RUNNER),'--seed','2023','--drop_out','--lr','9e-4','--k','5','--task','task_tcga_lung_conch','--results_dir',str(results),'--exp_code','MGPATH_CONCH_TCGA_LUNG_PSM5FOLD_FIXED30_S2023','--data_folder_s',str(INPUT/'features_s_1024'),'--data_folder_l',str(INPUT/'features_l_2048'),'--data_graph_dir_s',str(INPUT/'graphs_s_1024'),'--data_graph_dir_l',str(INPUT/'graphs_l_2048'),'--text_prompt_path',str(prompt_csv),'--split_dir','task_tcga_lung_conch_100','--max_epochs','30','--typeGNN','gat_conv','--ratio_graph','0.2']
update('RESUMING',resume_folds=[2,3,4],preserved_completed_folds=[0,1],reason='fold2 transient PermissionError on an otherwise readable graph file')
for fold in range(2,5):
 log=logs/f'fold{fold}_resume.log'; update('TRAINING',fold=fold,total_folds=5,log=str(log))
 with log.open('w',encoding='utf-8',errors='replace') as f:
  proc=subprocess.run(base+['--k_start',str(fold),'--k_end',str(fold+1)],cwd=INPUT,env=env,stdout=f,stderr=subprocess.STDOUT)
 if proc.returncode:
  update('FAILED',fold=fold,returncode=proc.returncode,log=str(log)); raise RuntimeError(f'Fold {fold} failed with {proc.returncode}')
 update('FOLD_COMPLETED',fold=fold,total_folds=5,log=str(log))
update('ALL_FOLDS_FINISHED',folds=[0,1,2,3,4],slides=1016,results=str(results))
