import inspect, runpy, sys, textwrap
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep')
src=ROOT/'third_party/MGPATH/src'
sys.path.insert(0,str(src))
if not hasattr(np,'Inf'): np.Inf=np.inf
# Resolve the pinned official PLIP checkpoint from the local verified snapshot.
from transformers import CLIPModel, CLIPProcessor
SNAP=str(ROOT/'hf_home/hub/models--vinid--plip/snapshots/67ade53ddd32195868f422585f72698ef5d15094')
if not Path(SNAP,'config.json').is_file(): raise FileNotFoundError(SNAP)
_orig_model_from_pretrained=CLIPModel.from_pretrained
def _map_model(name,*args,**kwargs): return _orig_model_from_pretrained(SNAP if str(name)=='vinid/plip' else name,*args,**kwargs)
CLIPModel.from_pretrained=staticmethod(_map_model)
_orig_processor_from_pretrained=CLIPProcessor.from_pretrained
def _map_processor(name,*args,**kwargs): return _orig_processor_from_pretrained(SNAP if str(name)=='vinid/plip' else name,*args,**kwargs)
CLIPProcessor.from_pretrained=staticmethod(_map_processor)
import utils.core_utils as core_utils
from datasets.dataset_generic import Generic_WSI_Classification_Dataset
from models.mgpath import MGPATH as PinnedMGPATH
_original_df_prep=Generic_WSI_Classification_Dataset.df_prep
def pandas_compatible_df_prep(data,label_dict,ignore,label_col):
    data=data.copy(); source=label_col if label_col!='label' else 'label'; data['label']=data[source].astype(object)
    return _original_df_prep(data,label_dict,ignore,'label')
Generic_WSI_Classification_Dataset.df_prep=staticmethod(pandas_compatible_df_prep)
class MGPATHPlipInputAdapter(PinnedMGPATH):
    def __init__(self,config,num_classes=3):
        super().__init__(config=config,num_classes=num_classes)
        if config.use_plip_backbone and not hasattr(self,'ImageMLP'): self.ImageMLP=torch.nn.Identity()
import time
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
import models.mgpath as mgpath_module
import torch
def _multiclass_do_ot(image_features, text_features, logit_scale_fct):
    b=image_features.shape[1]; N=text_features.shape[0]; n_cls=text_features.shape[1]; M=image_features.shape[0]; eps=0.1
    sim=torch.einsum('mbd,ncd->mnbc',image_features,text_features).contiguous().view(M,N,b*n_cls).permute(2,0,1)
    wdist=1.0-sim
    xx=torch.zeros(b*n_cls,M,dtype=sim.dtype,device=sim.device).fill_(1.0/M)
    yy=torch.zeros(b*n_cls,N,dtype=sim.dtype,device=sim.device).fill_(1.0/N)
    with torch.no_grad():
        T=mgpath_module.Sinkhorn(torch.exp(-wdist/eps),xx,yy)
        if torch.isnan(T).any(): return None
    sim_op=(T*sim).sum(dim=(1,2)).contiguous().view(b,n_cls)
    return logit_scale_fct.exp()*sim_op
mgpath_module.do_ot=_multiclass_do_ot
_original_auc=core_utils.roc_auc_score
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
_original_summary=core_utils.Accuracy_Logger.get_summary
def _safe_class_summary(self,c):
    acc,correct,count=_original_summary(self,c)
    return (float('nan') if acc is None else acc),correct,count
core_utils.Accuracy_Logger.get_summary=_safe_class_summary


core_utils.MGPATH=MGPATHPlipInputAdapter
def use_base_training_split(dataset,**kwargs): return dataset
core_utils.DatasetHandler=use_base_training_split
for name in ('validate','summary'):
    fn=getattr(core_utils,name); source=textwrap.dedent(inspect.getsource(fn))
    patched=source.replace('float(label.cpu().numpy())','float(label.cpu().item())').replace('float(pred.cpu().numpy())','float(pred.cpu().item())')
    if patched!=source: exec(compile(patched,fn.__code__.co_filename,'exec'),core_utils.__dict__)
runpy.run_path(str(ROOT/'main_mgpath_tasks.py'),run_name='__main__')


