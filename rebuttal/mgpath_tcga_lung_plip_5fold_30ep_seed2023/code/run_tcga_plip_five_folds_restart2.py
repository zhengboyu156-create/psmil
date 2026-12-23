from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
ROOT=Path('/mnt/a-3/mgpath_plip_tcga_30ep')
CODE=ROOT/'code'; INPUT=ROOT/'input'
PYTHON=Path('/root/miniconda3/envs/reg/bin/python')
RUNNER=CODE/'run_mgpath_plip_tcga_adapter.py'
STATUS=ROOT/'run_status_restart2.json'

def update(state, **details):
    obj={'state':state,'updated':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'max_epochs':30,'early_stopping':False,'seed':2023,**details}
    tmp=STATUS.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); os.replace(tmp,STATUS)

for folder in ('features_s_1024','features_l_2048','graphs_s_1024','graphs_l_2048'):
    n=sum(1 for _ in (INPUT/folder).glob('*'))
    if n!=1016: raise RuntimeError(f'{folder} has {n}/1016 files')
manifest=json.loads((ROOT/'input_manifest.json').read_text(encoding='utf-8'))
if manifest.get('slides')!=1016 or manifest.get('status')!='INPUTS_STAGED': raise RuntimeError('Input manifest is not complete')
text_file=INPUT/'text_features/lung_plip_text_features_mean_5_10_20x.pt'
prompt_csv=Path('/mnt/a-3/mgpath_conch_30ep/code/third_party/MGPATH/src/text_prompt/tcga_nsclc.csv')
env=os.environ.copy()
env.update({'PYTHONPATH':'/mnt/a-3/mgpath_conch_30ep/site-packages','TOKENIZERS_PARALLELISM':'false','HF_HUB_OFFLINE':'1','PYTHONUNBUFFERED':'1','MGPATH_PLIP_TEXT_LOW':str(text_file),'MGPATH_PLIP_TEXT_HIGH':str(text_file)})
results=ROOT/'results_restart1'; logs=ROOT/'logs/restart2'; results.mkdir(exist_ok=True); logs.mkdir(exist_ok=True)
config={'dataset':'TCGA-Lung PSM 1,016','backbone':'PLIP image features, 512-d; PLIP text features mean over 5x/10x/20x','splits':'same five fixed PSM folds as MGPATH-CONCH run','seed':2023,'max_epochs':30,'early_stopping':False,'lr':0.0009,'drop_out':True,'typeGNN':'gat_conv','ratio_graph':0.2,'method_note':'Matched MGPATH graph/attention/OT adapter using cached PLIP prototypes with a learnable feature-space context residual; no PLIP encoder is trained during MIL.'}
(ROOT/'run_config_restart2.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
base=[str(PYTHON),str(RUNNER),'--seed','2023','--drop_out','--lr','9e-4','--k','5','--task','task_tcga_lung_plip','--results_dir',str(results),'--exp_code','MGPATH_PLIP_TCGA_LUNG_PSM5FOLD_FIXED30_S2023_RESTART1','--data_folder_s',str(INPUT/'features_s_1024'),'--data_folder_l',str(INPUT/'features_l_2048'),'--data_graph_dir_s',str(INPUT/'graphs_s_1024'),'--data_graph_dir_l',str(INPUT/'graphs_l_2048'),'--text_prompt_path',str(prompt_csv),'--split_dir','task_tcga_lung_plip_100','--max_epochs','30','--typeGNN','gat_conv','--ratio_graph','0.2']
update('TRAINING',fold=2,total_folds=5,protocol='MGPATH-PLIP matched adaptation, exact five PSM folds, 30 epochs, no early stopping, restart after reboot')
for fold in range(2,5):
    log=logs/f'fold{fold}.log'; update('TRAINING',fold=fold,total_folds=5,log=str(log))
    with log.open('w',encoding='utf-8',errors='replace') as f:
        proc=subprocess.run(base+['--k_start',str(fold),'--k_end',str(fold+1)],cwd=INPUT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode:
        update('FAILED',fold=fold,returncode=proc.returncode,log=str(log)); raise RuntimeError(f'Fold {fold} failed with {proc.returncode}')
    update('FOLD_COMPLETED',fold=fold,total_folds=5,log=str(log))
update('ALL_FOLDS_FINISHED',folds=5,slides=1016,results=str(results))

