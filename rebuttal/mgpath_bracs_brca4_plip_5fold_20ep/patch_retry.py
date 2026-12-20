from pathlib import Path
R=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep');p=R/'run_mgpath_plip_adapter.py';t=p.read_text()
marker='import models.mgpath as mgpath_module'
block="""import time
from datasets.dataset_generic import Generic_MIL_Dataset
_orig_dataset_getitem=Generic_MIL_Dataset.__getitem__
def _retry_dataset_getitem(self,index):
    last=None
    for attempt in range(6):
        try: return _orig_dataset_getitem(self,index)
        except PermissionError as exc:
            last=exc
            if attempt==5: raise
            time.sleep(0.25*(2**attempt))
    raise last
Generic_MIL_Dataset.__getitem__=_retry_dataset_getitem
"""
if '_retry_dataset_getitem' not in t:t=t.replace(marker,block+marker)
p.write_text(t)
