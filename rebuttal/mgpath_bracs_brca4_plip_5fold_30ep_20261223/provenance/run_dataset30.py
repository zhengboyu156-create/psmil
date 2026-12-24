from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
ROOT=Path('/mnt/b-2/mgpath_bracs_plip_5fold_30ep')
INPUT=ROOT/'input'; LOGS=ROOT/'logs'; RESULTS=ROOT/'results'
PY='/root/miniconda3/envs/reg/bin/python'; NAME=os.environ['MG_DATASET']
CONFIG={
 'BRACS3':('task_bracs3','bracs_shared','BRACS3_MGPATH_PLIP_30EP','bracs3_plip_5x.csv'),
 'BRACS7':('task_bracs7','bracs_shared','BRACS7_MGPATH_PLIP_30EP','bracs7_plip_5x.csv'),
 'BRCA4':('task_tcga_brca_pam50','brca4_mgpath','BRCA4_MGPATH_PLIP_30EP','brca4_plip_5x.csv')
}
if NAME not in CONFIG: raise ValueError(NAME)
task,base,exp,prompt=CONFIG[NAME]
base_dir=INPUT/base
exp_dir=RESULTS/NAME/(exp+'_s2023')
LOGS.mkdir(parents=True,exist_ok=True); RESULTS.mkdir(parents=True,exist_ok=True)
env=os.environ.copy(); env.update({'PYTHONPATH':str(ROOT/'pydeps')+os.pathsep+str(ROOT/'third_party/MGPATH/src'),'HF_HOME':str(ROOT/'hf_home'),'HF_HUB_CACHE':str(ROOT/'hf_home'/'hub'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'})
args=[PY,str(ROOT/'run_mgpath_plip_adapter.py'),'--seed','2023','--drop_out','--lr','9e-4','--k','5','--task',task,'--results_dir',str(RESULTS/NAME),'--exp_code',exp,'--data_folder_s',str(base_dir/'features_s_1024'),'--data_folder_l',str(base_dir/'features_l_2048'),'--data_graph_dir_s',str(base_dir/'graphs_s_1024'),'--data_graph_dir_l',str(base_dir/'graphs_l_2048'),'--text_prompt_path',str(INPUT/'text_prompt'/prompt),'--split_dir',task+'_100','--max_epochs','30','--typeGNN','gat_conv','--ratio_graph','0.2','--use_plip_backbone','--freeze_text_encoder']
STATUS=ROOT/('status_'+NAME.lower()+'.json')
def update(state,**kw):
 obj={'state':state,'dataset':NAME,'updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'max_epochs':30,'seed':2023,'early_stopping':False,'optimizer':'Adam','learning_rate':9e-4,'dropout':True,'folds':5,**kw}
 tmp=STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); os.replace(tmp,STATUS)
for fold in range(int(os.environ.get('MG_FOLD_START','0')),5):
 pred=exp_dir/f'split_{fold}_results.pkl'; ckpt=exp_dir/f's_{fold}_checkpoint.pt'
 if pred.is_file() and ckpt.is_file(): update('FOLD_ALREADY_COMPLETE',fold=fold,results=str(exp_dir)); continue
 log=LOGS/(NAME.lower()+f'_fold{fold}.log'); update('TRAINING',fold=fold,total_folds=5,log=str(log))
 with log.open('w',encoding='utf-8') as stream: proc=subprocess.run(args+['--k_start',str(fold),'--k_end',str(fold+1)],cwd=INPUT,env=env,stdout=stream,stderr=subprocess.STDOUT)
 if proc.returncode: update('FAILED',fold=fold,returncode=proc.returncode,log=str(log)); raise SystemExit(proc.returncode)
 if not pred.is_file() or not ckpt.is_file(): update('FAILED',fold=fold,reason='missing fold prediction/checkpoint after zero exit',log=str(log)); raise SystemExit(5)
 update('FOLD_COMPLETED',fold=fold,total_folds=5,log=str(log),result=str(pred))
update('ALL_FOLDS_FINISHED',folds=5,results=str(exp_dir))
