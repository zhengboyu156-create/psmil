import csv, glob, json, os, pickle
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
ROOT=Path(__file__).resolve().parent
rows=[]
for dataset in ("BRACS3", "BRACS7", "BRCA4"):
    for path in sorted((ROOT/dataset).glob("split_*_results.pkl")):
        fold=int(path.stem.split("_")[1])
        pred=pickle.loads(path.read_bytes())
        items=list(pred.values())
        y=np.asarray([int(v["label"]) for v in items])
        probs=np.concatenate([np.asarray(v["prob"]).reshape(1,-1) for v in items],axis=0)
        yp=probs.argmax(axis=1)
        rows.append({"dataset":dataset,"fold":fold,"n_test":len(y),"AUC_macro_ovr":roc_auc_score(y,probs,multi_class="ovr",average="macro"),"BACC":balanced_accuracy_score(y,yp),"Macro_F1":f1_score(y,yp,average="macro"),"Accuracy":accuracy_score(y,yp)})
fields=list(rows[0])
with (ROOT/"metrics_per_fold.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
summary={}
for ds in ("BRACS3","BRACS7","BRCA4"):
    subset=[r for r in rows if r["dataset"]==ds]
    summary[ds]={}
    for key in ("AUC_macro_ovr","BACC","Macro_F1","Accuracy"):
        vals=np.asarray([r[key] for r in subset],dtype=float)
        summary[ds][key]={"mean":float(vals.mean()),"sample_sd":float(vals.std(ddof=1))}
(ROOT/"metrics_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
