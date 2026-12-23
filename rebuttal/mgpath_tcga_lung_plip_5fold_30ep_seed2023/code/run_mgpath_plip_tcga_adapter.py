import inspect, json, math, os, pickle, runpy, sys, textwrap, types
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT=Path(__file__).resolve().parent
SRC=Path('/mnt/a-3/mgpath_conch_30ep/code/third_party/MGPATH/src')
sys.path.insert(0,str(SRC))
if not hasattr(np,'Inf'): np.Inf=np.inf

# The adapted model uses precomputed PLIP text vectors and never instantiates
# the original token-level CLIP encoder. Keep the unused upstream imports inert.
_transformers=types.ModuleType('transformers')
_configuration_utils=types.ModuleType('transformers.configuration_utils')
class _PretrainedConfig: pass
_configuration_utils.PretrainedConfig=_PretrainedConfig
_transformers.configuration_utils=_configuration_utils
_transformers.CLIPModel=object
_transformers.CLIPProcessor=object
_attn_utils=types.ModuleType('transformers.modeling_attn_mask_utils')
_attn_utils._create_4d_causal_attention_mask=lambda *args,**kwargs: None
_attn_utils._prepare_4d_attention_mask=lambda *args,**kwargs: None
sys.modules.setdefault('transformers',_transformers)
sys.modules.setdefault('transformers.configuration_utils',_configuration_utils)
sys.modules.setdefault('transformers.modeling_attn_mask_utils',_attn_utils)
_clip=types.ModuleType('clip')
_simple_tokenizer=types.ModuleType('clip.simple_tokenizer')
class _SimpleTokenizer:
    def __init__(self,*args,**kwargs): pass
_simple_tokenizer.SimpleTokenizer=_SimpleTokenizer
_clip.simple_tokenizer=_simple_tokenizer
sys.modules.setdefault('clip',_clip)
sys.modules.setdefault('clip.simple_tokenizer',_simple_tokenizer)

import utils.core_utils as core_utils
from datasets.dataset_generic import Generic_WSI_Classification_Dataset, Generic_MIL_Dataset
import models.mgpath as mgpath_module
PinnedMGPATH=mgpath_module.MGPATH

# PLIP image features are 512-dimensional. MGPATH's default branch assumes
# 1024 dimensions, so use the cached 512-d PLIP feature size without initializing the PLIP encoder.
_train_source=textwrap.dedent(inspect.getsource(core_utils.train))
_old='config.input_size = 512 if args.use_plip_backbone else 1024'
_new="config.input_size = 512 if (args.use_plip_backbone or args.task == 'task_tcga_lung_plip') else 1024"
if _old not in _train_source: raise RuntimeError('MGPATH train config dimension expression changed')
exec(compile(_train_source.replace(_old,_new),core_utils.train.__code__.co_filename,'exec'),core_utils.__dict__)

# This TCGA run reads existing PLIP tensor caches through symlinks. The graph
# pickle stores only edge indices, so the same feature tensor supplies image and
# graph nodes without duplicating 11+ GB of embeddings on the mounted disk.
_original_mil_getitem=Generic_MIL_Dataset.__getitem__
def _tcga_plip_getitem(self,idx):
    sid=self.slide_data['slide_id'][idx]
    label=self.slide_data['label'][idx]
    ps=Path(self.data_dir_s)/f'{sid}.pt'
    pl=Path(self.data_dir_l)/f'{sid}.pt'
    if not (ps.is_file() and pl.is_file()):
        return _original_mil_getitem(self,idx)
    fs=torch.load(ps,map_location='cpu',weights_only=False).float()
    fl=torch.load(pl,map_location='cpu',weights_only=False).float()
    info=torch.load(Path('/mnt/a-3/plip/plip/image/tcga_lung/multi_zoom_map')/f'{sid}_map_info.pt',map_location='cpu',weights_only=False)
    ss=ps.resolve().parent.name.removeprefix('pt_files_')
    sl=pl.resolve().parent.name.removeprefix('pt_files_')
    def scale_value(mapping,scale):
        return next(v for k,v in mapping.items() if str(k).removesuffix('x')==scale.removesuffix('x'))
    cs=torch.as_tensor(scale_value(info['coords'],ss),dtype=torch.int64)
    cl=torch.as_tensor(scale_value(info['coords'],sl),dtype=torch.int64)
    with open(Path(self.data_graph_dir_s)/f'{sid}.pickle','rb') as f: es=pickle.load(f)['edges']
    with open(Path(self.data_graph_dir_l)/f'{sid}.pickle','rb') as f: el=pickle.load(f)['edges']
    return fs,cs,fs,es,fl,cl,fl,el,label
Generic_MIL_Dataset.__getitem__=_tcga_plip_getitem

# The fixed BRACS7 validation folds can omit a rare class. In that case sklearn's
# multiclass AUC rejects the full seven-column probability matrix. Average the
# one-vs-rest AUC over classes represented in that split, and keep the original
# sklearn behavior whenever all classes are present.
_original_roc_auc_score=core_utils.roc_auc_score
def _roc_auc_for_observed_classes(y_true,y_score,*args,**kwargs):
    labels=np.asarray(y_true)
    scores=np.asarray(y_score)
    if kwargs.get('multi_class') is not None and scores.ndim==2 and len(np.unique(labels))!=scores.shape[1]:
        aucs=[]
        for class_id in np.unique(labels).astype(int):
            binary=(labels==class_id).astype(int)
            if binary.min()!=binary.max() and 0<=class_id<scores.shape[1]:
                aucs.append(_original_roc_auc_score(binary,scores[:,class_id]))
        return float(np.mean(aucs)) if aucs else float('nan')
    return _original_roc_auc_score(y_true,y_score,*args,**kwargs)
core_utils.roc_auc_score=_roc_auc_for_observed_classes

_original_df_prep=Generic_WSI_Classification_Dataset.df_prep
def pandas_compatible_df_prep(data,label_dict,ignore,label_col):
    data=data.copy(); data['label']=data[label_col].astype(object)
    return _original_df_prep(data,label_dict,ignore,'label')
Generic_WSI_Classification_Dataset.df_prep=staticmethod(pandas_compatible_df_prep)

class MGPATHPlip(PinnedMGPATH):
    """MGPATH graph/attention/OT with matched, precomputed PLIP prompt vectors.
    It uses a small learnable feature-space context residual in place of PLIP token prompt tuning.
    """
    def __init__(self,config,num_classes=3):
        nn.Module.__init__(self)
        self.loss_ce=nn.CrossEntropyLoss()
        self.num_classes=int(num_classes); self.L=int(config.input_size); self.D=int(config.hidden_size)
        self.K=1; self.N=4; self.eps=0.1; self.max_iter=100
        self.ratio_graph=float(config.ratio_graph)
        self.ImageMLP=nn.Identity()
        low=torch.load(os.environ['MGPATH_PLIP_TEXT_LOW'],map_location='cpu',weights_only=False).float()
        high=torch.load(os.environ['MGPATH_PLIP_TEXT_HIGH'],map_location='cpu',weights_only=False).float()
        if tuple(low.shape)!=(self.num_classes,512) or tuple(high.shape)!=(self.num_classes,512):
            raise ValueError(f'PLIP text shape mismatch {tuple(low.shape)} {tuple(high.shape)} expected {(self.num_classes,512)}')
        base=torch.cat([low,high],dim=0).unsqueeze(0).repeat(self.N,1,1)
        self.register_buffer('plip_text_base',base)
        self.plip_context=nn.Parameter(torch.zeros(self.N,1,512))
        self.logit_scale=nn.Parameter(torch.tensor(math.log(1/0.07),dtype=torch.float32))
        self.norm=nn.LayerNorm(self.L)
        self.graph=mgpath_module.GNNmodel(config.typeGNN,config)
        self.learnable_image_center=nn.Parameter(torch.empty(64,1,self.L))
        nn.init.trunc_normal_(self.learnable_image_center,std=.02)

    def graph_adapter(self,node_features,edge_index):
        return self.graph(node_features,edge_index)

    def standard_attention(self,k_tensor,v_tensor):
        d_k=self.learnable_image_center.size(-1)
        attn_scores=torch.matmul(self.learnable_image_center,k_tensor.transpose(-2,-1))/math.sqrt(d_k)
        return torch.matmul(torch.softmax(attn_scores,dim=-1),v_tensor)

    def aggregator(self,input_x,M_graph):
        p=self.ratio_graph
        attn=(1-p)*self.standard_attention(input_x,input_x)+p*self.standard_attention(M_graph,M_graph)+self.learnable_image_center
        return self.norm(attn)

    def _ot(self,image_features,text_features):
        M=image_features.shape[0]; n_cls=self.num_classes; N=self.N; eps=self.eps
        sim=torch.einsum('mbd,ncd->mnbc',image_features,text_features).contiguous().view(M,N,n_cls).permute(2,0,1)
        wdist=1.0-sim
        xx=torch.full((n_cls,M),1.0/M,dtype=sim.dtype,device=sim.device)
        yy=torch.full((n_cls,N),1.0/N,dtype=sim.dtype,device=sim.device)
        with torch.no_grad():
            T=mgpath_module.Sinkhorn(torch.exp(-wdist/eps),xx,yy)
            if torch.isnan(T).any(): raise FloatingPointError('NaN in MGPATH PLIP Sinkhorn')
        return self.logit_scale.exp()*(T*sim).sum(dim=(1,2)).view(1,n_cls)

    def forward(self,x_s,node_s,edge_s,x_l,node_l,edge_l,label):
        text=torch.nn.functional.normalize(self.plip_text_base+self.plip_context,dim=2)
        low_text=text[:,:self.num_classes,:]; high_text=text[:,self.num_classes:,:]
        low=x_s.squeeze(0).float(); ns=node_s.squeeze(0).float(); es=edge_s.squeeze(0)
        low_graph=self.graph_adapter(ns,es)
        low_attn=self.aggregator(low,low_graph)
        high=x_l.squeeze(0).float(); nl=node_l.squeeze(0).float(); el=edge_l.squeeze(0)
        high_graph=self.graph_adapter(nl,el)
        high_attn=self.aggregator(high,high_graph)
        low_norm=torch.nn.functional.normalize(low_attn,dim=2)
        high_norm=torch.nn.functional.normalize(high_attn,dim=2)
        logits=self._ot(low_norm,low_text)+self._ot(high_norm,high_text)
        loss=self.loss_ce(logits,label)
        prob=torch.softmax(logits,dim=1); pred=torch.topk(prob,1,dim=1)[1]
        return prob,pred,loss

core_utils.MGPATH=MGPATHPlip
core_utils.DatasetHandler=lambda dataset,**kwargs: dataset
for name in ('validate','summary'):
    fn=getattr(core_utils,name); source=textwrap.dedent(inspect.getsource(fn))
    patched=source.replace('float(label.cpu().numpy())','float(label.cpu().item())').replace('float(pred.cpu().numpy())','float(pred.cpu().item())')
    patched=patched.replace("print('class {}: acc {:.4f}, correct {}/{}'.format(i, acc, correct, count))", "print('class {}: acc {:.4f}, correct {}/{}'.format(i, acc if acc is not None else float('nan'), correct, count))")
    if patched!=source: exec(compile(patched,fn.__code__.co_filename,'exec'),core_utils.__dict__)

main_path=SRC/'main.py'
source=main_path.read_text(encoding='utf-8')
needle='else:\n    raise NotImplementedError'
branches='''elif args.task == 'task_bracs3':
    args.n_classes=3
    dataset=Generic_MIL_Dataset(csv_path='dataset_csv/BRACS3.csv',data_dir_s=args.data_folder_s,data_dir_l=args.data_folder_l,data_graph_dir_s=args.data_graph_dir_s,data_graph_dir_l=args.data_graph_dir_l,shuffle=False,print_info=True,label_dict={'Benign':0,'Atypia':1,'Malignant':2},patient_strat=False,ignore=[])
elif args.task == 'task_bracs7':
    args.n_classes=7
    dataset=Generic_MIL_Dataset(csv_path='dataset_csv/BRACS7.csv',data_dir_s=args.data_folder_s,data_dir_l=args.data_folder_l,data_graph_dir_s=args.data_graph_dir_s,data_graph_dir_l=args.data_graph_dir_l,shuffle=False,print_info=True,label_dict={'N':0,'PB':1,'UDH':2,'FEA':3,'ADH':4,'DCIS':5,'IC':6},patient_strat=False,ignore=[])
elif args.task == 'task_brca4':
    args.n_classes=4
    dataset=Generic_MIL_Dataset(csv_path='dataset_csv/BRCA4.csv',data_dir_s=args.data_folder_s,data_dir_l=args.data_folder_l,data_graph_dir_s=args.data_graph_dir_s,data_graph_dir_l=args.data_graph_dir_l,shuffle=False,print_info=True,label_dict={'LumA':0,'LumB':1,'Basal':2,'HER2':3},patient_strat=False,ignore=[])
elif args.task == 'task_tcga_lung_plip':
    args.n_classes=2
    dataset=Generic_MIL_Dataset(csv_path='dataset_csv/TCGA_Lung_subtyping.csv',data_dir_s=args.data_folder_s,data_dir_l=args.data_folder_l,data_graph_dir_s=args.data_graph_dir_s,data_graph_dir_l=args.data_graph_dir_l,shuffle=False,print_info=True,label_dict={'LUAD':0,'LUSC':1},patient_strat=False,ignore=[])
else:
    raise NotImplementedError'''
if source.count(needle)!=1: raise RuntimeError('could not uniquely patch MGPATH task dispatch')
source=source.replace(needle,branches)
if __name__ == '__main__':
    namespace={'__name__':'__main__','__file__':str(main_path)}
    exec(compile(source,str(main_path),'exec'),namespace)


