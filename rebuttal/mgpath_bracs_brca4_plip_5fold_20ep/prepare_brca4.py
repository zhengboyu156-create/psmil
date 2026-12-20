from pathlib import Path
from collections import Counter
import csv,json,glob,pickle,time
import h5py,numpy as np,pandas as pd,torch
from scipy.spatial import cKDTree
ROOT=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep');INPUT=ROOT/'input';ASSETS=ROOT/'input_assets';SRC=Path('/mnt/a-3/brca4-plip/plip_features')
def edges(coords,expected):
 gaps=[]
 for ax in (0,1):gaps.extend(int(v) for v in np.diff(np.unique(coords[:,ax])) if v>0)
 band=[v for v in gaps if abs(v-expected)<=expected*.2]
 if not band:
  n=len(coords); kk=min(5,n); _,ii=cKDTree(coords.astype(np.float64)).query(coords.astype(np.float64),k=kk); return torch.tensor([(a,b) for a in range(n) for b in ii[a,1:]],dtype=torch.long).t().contiguous(),-1
 c=Counter(band);sp=max(c,key=lambda v:c[v]/(1+abs(v-expected)));idx={tuple(map(int,q)):i for i,q in enumerate(coords)};e=[]
 for i,(x,y) in enumerate(coords):
  for q in ((x-sp,y),(x+sp,y),(x,y-sp),(x,y+sp)):
   j=idx.get((int(q[0]),int(q[1])))
   if j is not None:e.append((i,j))
 if not e:raise RuntimeError('empty graph')
 return torch.tensor(e,dtype=torch.long).t().contiguous(),sp
csvpath=glob.glob('/mnt/a-3/brca4-plip/**/BRCA_Molecular_PAM50_4class.csv',recursive=True)[0];b=pd.read_csv(csvpath,dtype={'slide_id':str,'case_id':str});ids=b.slide_id.tolist()
if len(ids)!=517 or len(set(ids))!=517:raise RuntimeError('expected 517 unique BRCA4 slides')
out=INPUT/'brca4_mgpath'; stats={}
for key,mag,coordkey,expected in [('s_1024','10x','10',1024),('l_2048','5x','5',2048)]:
 fd=out/f'features_{key}';gd=out/f'graphs_{key}';fd.mkdir(parents=True,exist_ok=True);gd.mkdir(parents=True,exist_ok=True);nn=ne=0;sc=Counter()
 for ix,sid in enumerate(ids,1):
  fp=SRC/f'pt_files_{mag}'/f'{sid}.pt';mp=SRC/'multi_zoom_map'/f'{sid}_map_info.pt'
  if not fp.exists() or not mp.exists():raise FileNotFoundError(f'{sid} {mag}')
  feat=torch.load(fp,map_location='cpu',weights_only=False).detach().to(dtype=torch.float32,device='cpu').contiguous();mi=torch.load(mp,map_location='cpu',weights_only=False);coordsdict=mi['coords'];coords=np.asarray(coordsdict.get(coordkey,coordsdict.get(int(coordkey))),dtype=np.int32)
  if feat.ndim!=2 or feat.shape[1]!=512 or len(feat)!=len(coords):raise RuntimeError(f'{sid} mismatch {feat.shape} {coords.shape}')
  with h5py.File(fd/f'{sid}.h5','w') as f:f.create_dataset('features',data=feat.numpy(),compression='lzf',shuffle=True);f.create_dataset('coords',data=coords,compression='lzf',shuffle=True)
  eg,sp=edges(coords,expected)
  with open(gd/f'{sid}.pickle','wb') as f:pickle.dump({'nodes':feat,'edges':eg},f,protocol=pickle.HIGHEST_PROTOCOL)
  nn+=len(feat);ne+=eg.shape[1];sc[str(sp)]+=1
  if ix%100==0:print('BRCA4',mag,ix,'/517',flush=True)
 stats[key]={'slides':len(ids),'nodes':nn,'directed_edges':ne,'spacing_counts':dict(sc)}
# dataset rows, stable class order LumA, LumB, Basal, HER2
labels={0:'LumA',1:'LumB',2:'Basal',3:'HER2'}
rows=[[r.slide_id,r.slide_id,'na',r.case_id,labels[int(r.label)],r.slide_id] for r in b.itertuples(index=False)]
INPUT.joinpath('dataset_csv').mkdir(exist_ok=True);pd.DataFrame(rows,columns=['id','filename','md5','case_id','label','slide_id']).to_csv(INPUT/'dataset_csv/BRCA4.csv',index=False)
srcspl=ASSETS/'splits/BRCA4';dest=INPUT/'splits/task_tcga_brca_pam50_100';dest.mkdir(parents=True,exist_ok=True);sizes=[];allids=set(ids)
for fold in range(5):
 x=pd.read_csv(srcspl/f'split_{fold}.csv',dtype=str).drop(columns=['Unnamed: 0'],errors='ignore');vals={c:[str(v) for v in x[c].dropna().tolist()] for c in ['train','val','test']};flat=sum(vals.values(),[])
 if len(flat)!=len(set(flat)) or set(flat)!=allids:raise RuntimeError(f'fold {fold} partition error')
 pd.DataFrame({c:pd.Series(vals[c]) for c in ['train','val','test']}).to_csv(dest/f'splits_{fold}.csv',index=False);sizes.append({c:len(vals[c]) for c in vals})
prompt=json.load(open('/mnt/a-3/brca4-plip/prompt_json/brca_molecular_prompts.json',encoding='utf-8-sig'));order=prompt['class_order'];p5=prompt['prompts']['5x'];destp=INPUT/'text_prompt/brca4_plip_5x.csv';destp.parent.mkdir(parents=True,exist_ok=True)
with destp.open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);[w.writerow([p5[k][0]]) for k in order]
manifest={'generated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'feature_scales':{'small':'10x','large':'5x'},'max_epochs':20,'early_stopping':False,'seed':2023,'datasets':{'BRCA4':{'slides':517,'classes':4,'split_sizes':sizes,'prompt_order':order,'prompt_source':'existing BRCA4-PLIP stage4 prompt JSON','feature_graphs':stats}}}
(ROOT/'brca4_input_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False));print(json.dumps(manifest,indent=2,ensure_ascii=False))
