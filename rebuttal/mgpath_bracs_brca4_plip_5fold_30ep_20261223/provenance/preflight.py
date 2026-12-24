from pathlib import Path
import glob, os
import h5py, pandas as pd
ROOT=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep/input')
items=[('BRACS3','bracs_shared','task_bracs3_100','bracs3_plip_5x.csv',3),('BRACS7','bracs_shared','task_bracs7_100','bracs7_plip_5x.csv',7),('BRCA4','brca4_mgpath','task_tcga_brca_pam50_100','brca4_plip_5x.csv',4)]
for ds,base,task,prompt,ncls in items:
 csv=ROOT/'dataset_csv'/f'{ds}.csv'; df=pd.read_csv(csv,dtype={'slide_id':str}); ids=set(df.slide_id)
 assert len(ids)==len(df),f'{ds}: duplicate slide IDs'
 print(ds,'slides',len(ids),'classes',df.label.value_counts().to_dict())
 for folder in ('features_s_1024','features_l_2048','graphs_s_1024','graphs_l_2048'):
  p=ROOT/base/folder; files=[x for x in p.iterdir() if x.is_file()]; names={x.stem for x in files}; missing=ids-names
  assert not missing,f'{ds} {folder} missing {len(missing)} slides'
  print(' ',folder,len(files),'complete')
  if folder.startswith('features'):
   sample=next(x for x in files if x.suffix=='.h5')
   with h5py.File(sample,'r') as h:
    f=h['features']; c=h['coords']; assert f.ndim==2 and f.shape[1]==512 and c.shape==(f.shape[0],2),(ds,folder,f.shape,c.shape)
 for i in range(5):
  p=ROOT/'splits'/task/f'splits_{i}.csv'; split=pd.read_csv(p,dtype=str).fillna('')
  assert list(split.columns)==['train','val','test'],(ds,i,split.columns.tolist())
  sets=[set(split[c])-set(['']) for c in split.columns]
  assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]),f'{ds} fold {i} overlap'
  assert set.union(*sets)==ids,f'{ds} fold {i} coverage mismatch'
 prompt_df=pd.read_csv(ROOT/'text_prompt'/prompt,header=None)
 assert prompt_df.shape[0]==2*ncls,f'{ds} text prompt rows {prompt_df.shape[0]} expected {2*ncls}'
 print(' folds=5, text prompts',prompt_df.shape)
print('PLIP 30ep preflight passed')
