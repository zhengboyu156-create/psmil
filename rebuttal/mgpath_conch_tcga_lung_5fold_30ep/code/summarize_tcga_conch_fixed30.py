import csv,json,pickle
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
ROOT=Path('/mnt/a-3/mgpath_conch_tcga_30ep')
RESULT=ROOT/'results/MGPATH_CONCH_TCGA_LUNG_PSM5FOLD_FIXED30_S2023_s2023'
rows=[]
for fold in range(5):
    with (RESULT/f'splits_{fold}.csv').open(newline='',encoding='utf-8-sig') as f: split=list(csv.DictReader(f))
    expected={r['test'] for r in split if r.get('test')}
    with (RESULT/f'split_{fold}_results.pkl').open('rb') as f: pred=pickle.load(f)
    ids=set(pred)
    if ids != expected: raise RuntimeError(f'fold {fold}: prediction IDs {len(ids)} != expected {len(expected)}; missing={len(expected-ids)} extra={len(ids-expected)}')
    ordered=sorted(pred); y=np.asarray([int(pred[s]['label']) for s in ordered],dtype=int)
    prob=np.asarray([np.asarray(pred[s]['prob']).reshape(-1) for s in ordered],dtype=float)
    if prob.shape!=(len(y),2) or not np.isfinite(prob).all(): raise RuntimeError(f'fold {fold}: invalid probs {prob.shape}')
    yh=prob.argmax(axis=1)
    rows.append({'fold':fold,'n_test':len(y),'AUC':float(roc_auc_score(y,prob[:,1])),'BACC':float(balanced_accuracy_score(y,yh)),'Macro-F1':float(f1_score(y,yh,labels=[0,1],average='macro',zero_division=0)),'Accuracy':float(accuracy_score(y,yh))})
fields=['fold','n_test','AUC','BACC','Macro-F1','Accuracy']
with (ROOT/'per_fold_metrics_fixed30.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
summary={}
for m in fields[2:]:
    a=np.asarray([r[m] for r in rows],float); summary[m]={'mean':float(a.mean()),'sd_sample':float(a.std(ddof=1)),'fold_values':list(map(float,a))}
obj={'protocol':'MGPATH-CONCH TCGA-Lung fixed 30 epochs, five fixed folds, seed 2023, no early stopping','n_folds':5,'test_rows_total':sum(r['n_test'] for r in rows),'sd':'sample standard deviation across five fixed folds','folds':rows,'metrics':summary}
(ROOT/'summary_metrics_fixed30.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')
print(json.dumps(obj,indent=2))
