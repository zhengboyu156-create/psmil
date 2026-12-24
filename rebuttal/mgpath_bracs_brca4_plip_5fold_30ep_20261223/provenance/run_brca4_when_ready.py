import json, os, subprocess, time
from pathlib import Path
ROOT=Path("/mnt/b-2/mgpath_bracs_plip_5fold_30ep")
PY="/root/miniconda3/envs/reg/bin/python"
status=ROOT/"staged_controller_status.json"
def get(name):
 p=ROOT/("status_"+name.lower()+".json")
 try: return json.loads(p.read_text()).get("state")
 except Exception: return "MISSING"
def write(state,**kw):
 d={"state":state,"updated":time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw}; t=status.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2)); os.replace(t,status)
write("WAITING_FOR_BRACS3_AND_BRACS7")
while True:
 states={n:get(n) for n in ("BRACS3","BRACS7")}
 if any(x=="FAILED" for x in states.values()): write("FAILED",states=states); raise SystemExit(7)
 if all(x=="ALL_FOLDS_FINISHED" for x in states.values()): break
 write("RUNNING_BRACS3_AND_BRACS7",states=states)
 time.sleep(60)
write("STARTING_BRCA4",states=states)
env=os.environ.copy(); env["MG_DATASET"]="BRCA4"; env["MG_FOLD_START"]="0"
with (ROOT/"logs"/"brca4_controller.log").open("w") as f: rc=subprocess.run([PY,str(ROOT/"run_dataset30.py")],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
write("ALL_DATASETS_FINISHED" if rc==0 else "FAILED",brca4_returncode=rc)
raise SystemExit(rc)
