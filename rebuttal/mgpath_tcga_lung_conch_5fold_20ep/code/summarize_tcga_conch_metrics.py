import csv
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

ROOT=Path('/mnt/a-3/mgpath_conch_tcga_20ep')
RESULT=ROOT/'results/MGPATH_CONCH_TCGA_LUNG_PSM5FOLD_FIXED20_S2023_s2023'
SPLITS=ROOT/'input/splits/task_tcga_lung_conch_100'
rows=[]
for fold in range(5):
    split=[]
    with (SPLITS/f'splits_{fold}.csv').open(newline='',encoding='utf-8-sig') as f:
        split=list(csv.DictReader(f))
    expected={r['test'] for r in split if r.get('test')}
    with (RESULT/f'split_{fold}_results.pkl').open('rb') as f:
        pred=pickle.load(f)
    ids=set(pred)
    if ids != expected:
        raise RuntimeError(f'Fold {fold} prediction IDs {len(ids)} != expected test IDs {len(expected)}; missing={len(expected-ids)} extra={len(ids-expected)}')
    ordered=sorted(pred)
    y=np.asarray([int(pred[s]['label']) for s in ordered],dtype=int)
    prob=np.asarray([np.asarray(pred[s]['prob']).reshape(-1) for s in ordered],dtype=float)
    if prob.shape!=(len(y),2) or not np.isfinite(prob).all():
        raise RuntimeError(f'Fold {fold} invalid probability shape or non-finite values {prob.shape}')
    yh=prob.argmax(axis=1)
    row={'fold':fold,'n_test':len(y),'AUC':float(roc_auc_score(y,prob[:,1])),'BACC':float(balanced_accuracy_score(y,yh)),'Macro-F1':float(f1_score(y,yh,labels=[0,1],average='macro',zero_division=0)),'Accuracy':float(accuracy_score(y,yh))}
    rows.append(row)

fields=['fold','n_test','AUC','BACC','Macro-F1','Accuracy']
with (ROOT/'per_fold_metrics.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
summary={}
for metric in fields[2:]:
    a=np.asarray([r[metric] for r in rows],dtype=float)
    summary[metric]={'mean':float(a.mean()),'sd_sample':float(a.std(ddof=1)),'fold_values':[float(x) for x in a]}
obj={'n_folds':5,'test_rows_total':sum(r['n_test'] for r in rows),'metrics':summary,'folds':rows,'sd':'sample standard deviation across five fixed folds'}
(ROOT/'summary_metrics.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')
print(json.dumps(obj,indent=2))
