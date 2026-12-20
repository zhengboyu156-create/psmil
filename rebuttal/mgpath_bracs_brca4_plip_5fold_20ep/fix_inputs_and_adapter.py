from pathlib import Path
R=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep')
for ds in ['bracs7','bracs3']:
 p=R/'logs'/f'{ds}_fold0.log'
 if p.exists() and not (R/'logs'/f'{ds}_fold0_initial_prompt_shape_error.log').exists(): p.rename(R/'logs'/f'{ds}_fold0_initial_prompt_shape_error.log')
p=R/'prepare_brca4.py';p.write_text(p.read_text().replace("out=INPUT/'brca4_shared'","out=INPUT/'brca4_mgpath'"))
p=R/'run_dataset.py';p.write_text(p.read_text().replace("'BRCA4':('task_tcga_brca_pam50','brca4_shared'","'BRCA4':('task_tcga_brca_pam50','brca4_mgpath'"))
p=R/'run_mgpath_plip_adapter.py';t=p.read_text(encoding='utf-8')
marker='core_utils.MGPATH=MGPATHPlipInputAdapter'
patch="""import models.mgpath as mgpath_module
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
"""
if 'def _multiclass_do_ot' not in t:t=t.replace(marker,patch+marker)
p.write_text(t,encoding='utf-8')
