from pathlib import Path
R=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep');p=R/'run_mgpath_plip_adapter.py';t=p.read_text()
marker='mgpath_module.do_ot=_multiclass_do_ot'
block="""_original_auc=core_utils.roc_auc_score
def _robust_multiclass_auc(y_true,y_score,*args,**kwargs):
    try: return _original_auc(y_true,y_score,*args,**kwargs)
    except ValueError as exc:
        yy=np.asarray(y_true); ss=np.asarray(y_score)
        if ss.ndim!=2 or 'number of classes' not in str(exc).lower(): raise
        vals=[]; skipped=[]
        for cls in range(ss.shape[1]):
            binary=(yy==cls).astype(np.int32)
            if np.unique(binary).size<2: skipped.append(cls); continue
            vals.append(_original_auc(binary,ss[:,cls]))
        if not vals: raise
        print(f'[AUC fallback] averaging one-vs-rest AUC over represented classes; omitted absent classes={skipped}',flush=True)
        return float(np.mean(vals))
core_utils.roc_auc_score=_robust_multiclass_auc
"""
if '_robust_multiclass_auc' not in t:t=t.replace(marker,marker+'\n'+block)
p.write_text(t)
p=R/'run_dataset.py';t=p.read_text().replace('for fold in range(5):','for fold in range(int(os.environ.get(\'MG_FOLD_START\',\'0\')),5):');p.write_text(t)
