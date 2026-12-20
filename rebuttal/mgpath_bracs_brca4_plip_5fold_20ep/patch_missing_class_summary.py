from pathlib import Path
R=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep');p=R/'run_mgpath_plip_adapter.py';t=p.read_text();marker='core_utils.roc_auc_score=_robust_multiclass_auc'
block="""_original_summary=core_utils.Accuracy_Logger.get_summary
def _safe_class_summary(self,c):
    acc,correct,count=_original_summary(self,c)
    return (float('nan') if acc is None else acc),correct,count
core_utils.Accuracy_Logger.get_summary=_safe_class_summary
"""
if '_safe_class_summary' not in t:t=t.replace(marker,marker+'\n'+block)
p.write_text(t)
log=R/'logs/bracs7_fold1.log'
if log.exists():log.rename(R/'logs/bracs7_fold1_validation_missingclass_error.log')
