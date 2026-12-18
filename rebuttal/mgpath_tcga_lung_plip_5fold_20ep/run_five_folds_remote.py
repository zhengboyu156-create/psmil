import json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path('/root/autodl-tmp/mgpath_tcga_lung_plip_psm5fold_20ep')
INPUT=ROOT/'input'; LOGS=ROOT/'logs'; RESULTS=ROOT/'results'; LOGS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
PYTHON='/root/miniconda3/envs/reg/bin/python'
STATUS=ROOT/'run_status.json'
def update(state,**kw):
    obj={'state':state,'updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kw}
    tmp=STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); os.replace(tmp,STATUS)
manifest=json.loads((ROOT/'remote_input_manifest.json').read_text())
if manifest.get('slides')!=1016: raise RuntimeError('Remote input coverage is incomplete')
if manifest.get('max_epochs')!=20 or manifest.get('early_stopping') is not False: raise RuntimeError('Protocol must be 20 epochs with early stopping disabled')
env=os.environ.copy(); env.update({'PYTHONPATH':str(ROOT/'pydeps')+os.pathsep+str(ROOT/'third_party/MGPATH/src'),'HF_HOME':str(ROOT/'hf_home'),'HF_HUB_CACHE':str(ROOT/'hf_home'/'hub'),'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1'})
base=[PYTHON,str(ROOT/'run_mgpath_plip_adapter.py'),'--seed','2023','--drop_out','--lr','9e-4','--k','5','--task','task_tcga_lung_subtyping','--results_dir',str(RESULTS),'--exp_code','MGPATH_PLIP_TCGA_LUNG_PSM5FOLD_FULL_20EP','--data_folder_s',str(INPUT/'features_s_1024'),'--data_folder_l',str(INPUT/'features_l_2048'),'--data_graph_dir_s',str(INPUT/'graphs_s_1024'),'--data_graph_dir_l',str(INPUT/'graphs_l_2048'),'--text_prompt_path',str(INPUT/'text_prompt'/'tcga_nsclc.csv'),'--split_dir','task_tcga_lung_subtyping_100','--max_epochs','20','--typeGNN','gat_conv','--ratio_graph','0.2','--use_plip_backbone','--freeze_text_encoder']
for fold in range(5):
    log=LOGS/f'fold{fold}.log'; update('TRAINING',fold=fold,total_folds=5,max_epochs=20,early_stopping=False,log=str(log),slides=1016)
    with log.open('w',encoding='utf-8') as f:
        proc=subprocess.run(base+['--k_start',str(fold),'--k_end',str(fold+1)],cwd=INPUT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode:
        update('FAILED',fold=fold,returncode=proc.returncode,log=str(log)); raise RuntimeError(f'fold {fold} failed, inspect {log}')
    update('FOLD_COMPLETED',fold=fold,total_folds=5,max_epochs=20,log=str(log))
summary=subprocess.run([PYTHON,str(ROOT/'summarize_mgpath_plip_results.py')],cwd=ROOT,env=env)
if summary.returncode: update('METRIC_SUMMARY_FAILED',returncode=summary.returncode); raise RuntimeError('Metric summary failed')
update('ALL_FOLDS_FINISHED',folds=5,slides=1016,max_epochs=20,early_stopping=False,results=str(RESULTS))
