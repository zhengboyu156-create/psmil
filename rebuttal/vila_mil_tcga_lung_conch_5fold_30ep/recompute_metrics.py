from __future__ import annotations
import json, pickle, shutil, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, accuracy_score
root=Path('/mnt/a-3/vila_tcga_conch_30ep')
out=root/'results'/'TCGA_LUNG_VILA_CONCH_10X20_30EP_s2023'
prepared=root/'input'
fold_rows=[]; all_rows=[]
for fold in range(5):
    split=pd.read_csv(prepared/'splits'/'task_tcga_lung_subtyping_100'/f'splits_{fold}.csv',dtype=str).fillna('')
    expected={x for x in split['test'] if x}
    pred_path=out/f'split_{fold}_results.pkl'
    with pred_path.open('rb') as f: pred=pickle.load(f)
    got=set(pred)
    if got!=expected: raise RuntimeError(f'fold {fold} prediction/test coverage mismatch {len(got)} vs {len(expected)}; missing {len(expected-got)} extra {len(got-expected)}')
    ids=sorted(pred)
    y=np.array([int(pred[s]['label']) for s in ids],dtype=int)
    probs=np.concatenate([np.asarray(pred[s]['prob'],dtype=float).reshape(1,-1) for s in ids],axis=0)
    if probs.shape!=(len(ids),2) or not np.isfinite(probs).all(): raise RuntimeError(f'bad prediction probabilities on fold {fold}')
    yh=probs.argmax(axis=1)
    row={'fold':fold,'n_test':len(ids),'test_auc':roc_auc_score(y,probs[:,1]),'test_bacc':balanced_accuracy_score(y,yh),'test_macro_f1':f1_score(y,yh,average='macro'),'test_accuracy':accuracy_score(y,yh)}
    fold_rows.append(row)
    all_rows.extend({'slide_id':sid,'label':int(pred[sid]['label']),'prob_luad':float(np.asarray(pred[sid]['prob']).reshape(-1)[0]),'prob_lusc':float(np.asarray(pred[sid]['prob']).reshape(-1)[1]),'predicted_label':int(np.asarray(pred[sid]['prob']).argmax())} for sid in ids)
if len(all_rows)!=1016 or len({r['slide_id'] for r in all_rows})!=1016: raise RuntimeError(f'expected 1016 unique heldout predictions, got {len(all_rows)} rows/{len({r["slide_id"] for r in all_rows})} unique')
fr=pd.DataFrame(fold_rows)
metrics=['test_auc','test_bacc','test_macro_f1','test_accuracy']
summary=pd.DataFrame({'metric':['mean','std']})
for m in metrics:
    summary[m]=[fr[m].mean(),fr[m].std(ddof=0)]
yp=np.array([r['label'] for r in all_rows]); pp=np.column_stack(([r['prob_luad'] for r in all_rows],[r['prob_lusc'] for r in all_rows])); pred=pp.argmax(axis=1)
pooled={'n_test':len(yp),'auc':float(roc_auc_score(yp,pp[:,1])),'bacc':float(balanced_accuracy_score(yp,pred)),'macro_f1':float(f1_score(yp,pred,average='macro')),'accuracy':float(accuracy_score(yp,pred))}
for fname in ('summary.csv','result.csv'):
    f=out/fname
    if f.exists(): shutil.copy2(f,out/(f.stem+'_raw_upstream'+f.suffix))
fr.to_csv(out/'summary.csv',index=False)
summary.to_csv(out/'result.csv',index=False)
pd.DataFrame(all_rows).sort_values('slide_id').to_csv(out/'predictions_all_folds.csv',index=False)
report={'method':'recomputed from per-slide probabilities in split_*_results.pkl','prediction_coverage':'each of 1016 target slides appears exactly once as held-out test data','fold_metrics':fold_rows,'mean_std_population':{m:{'mean':float(fr[m].mean()),'std':float(fr[m].std(ddof=0))} for m in metrics},'pooled_metrics':pooled,'note':'The original ViLa summary() implementation appended test labels/predictions after the loop, so its printed and CSV Macro-F1 was based on only the final sample. The raw upstream CSVs were preserved with *_raw_upstream.csv names. Corrected CSVs replace them.'}
(out/'metrics_recomputed.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
