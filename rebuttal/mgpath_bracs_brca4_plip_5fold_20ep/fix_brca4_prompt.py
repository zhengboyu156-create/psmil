import json,csv
from pathlib import Path
R=Path('/mnt/b-2/mgpath_bracs_plip_5fold_20ep');d=json.load(open('/mnt/a-3/brca4-plip/prompt_json/brca_molecular_prompts.json',encoding='utf-8-sig'));rows=[]
for scale in ['5x','10x']:
 for cls in d['class_order']:rows.append(d['prompts'][scale][cls][0])
with open(R/'input/text_prompt/brca4_plip_5x.csv','w',newline='',encoding='utf-8') as f:
 w=csv.writer(f);[w.writerow([v]) for v in rows]
log=R/'logs/brca4_fold0.log'
if log.exists():log.rename(R/'logs/brca4_fold0_initial_prompt_shape_error.log')
