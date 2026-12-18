import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, accuracy_score
ROOT=Path('/root/autodl-tmp/mgpath_tcga_lung_plip_psm5fold_20ep')
RESULT=ROOT/'results'/'MGPATH_PLIP_TCGA_LUNG_PSM5FOLD_FULL_20EP_s2023'
rows=[]; folds=[]
for fold in range(5):
    p=RESULT/f'split_{fold}_results.pkl'
    if not p.exists(): continue
    with p.open('rb') as f: records=pickle.load(f)
    fr=[]
    for sid,item in records.items():
        probs=np.asarray(item['prob'],dtype=float).reshape(-1); label=int(item['label'])
        if len(probs)!=2 or not np.isfinite(probs).all(): raise RuntimeError(f'bad probs fold={fold} slide={sid}')
        row={'fold':fold,'slide_id':str(sid),'label':label,'prob_LUAD':float(probs[0]),'prob_LUSC':float(probs[1]),'pred':int(np.argmax(probs))}; rows.append(row); fr.append(row)
    y=np.array([r['label'] for r in fr]); pred=np.array([r['pred'] for r in fr]); p1=np.array([r['prob_LUSC'] for r in fr])
    folds.append({'fold':fold,'n_test':len(y),'auc':float(roc_auc_score(y,p1)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),'accuracy':float(accuracy_score(y,pred))})
if not folds: raise SystemExit('No completed prediction files')
(ROOT/'predictions_per_slide.csv').write_text(pd.DataFrame(rows).sort_values(['fold','slide_id']).to_csv(index=False))
pd.DataFrame(folds).to_csv(ROOT/'metrics_per_fold.csv',index=False)
summary={'completed_folds':[r['fold'] for r in folds],'n_test_total_across_fixed_folds':sum(r['n_test'] for r in folds),'folds_are_not_independent_seeds':True,'mean_population_std':{k:{'mean':float(np.mean([r[k] for r in folds])),'std':float(np.std([r[k] for r in folds]))} for k in ('auc','balanced_accuracy','macro_f1','accuracy')}}
(ROOT/'metrics_summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
