import inspect, runpy, sys, textwrap
from pathlib import Path
import numpy as np
import torch
ROOT=Path('/root/autodl-tmp/mgpath_tcga_lung_plip_psm5fold_20ep')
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
core_utils.MGPATH=MGPATHPlipInputAdapter
def use_base_training_split(dataset,**kwargs): return dataset
core_utils.DatasetHandler=use_base_training_split
for name in ('validate','summary'):
    fn=getattr(core_utils,name); source=textwrap.dedent(inspect.getsource(fn))
    patched=source.replace('float(label.cpu().numpy())','float(label.cpu().item())').replace('float(pred.cpu().numpy())','float(pred.cpu().item())')
    if patched!=source: exec(compile(patched,fn.__code__.co_filename,'exec'),core_utils.__dict__)
runpy.run_path(str(src/'main.py'),run_name='__main__')


