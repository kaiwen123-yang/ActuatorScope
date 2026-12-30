"""Use the original fit and an explicit archive writer. The failed first graph had no usable outputs."""
import dataclasses
import sys,os,json
from pathlib import Path
import mx_jxcal as cal
from mx_flow import dep,result
from dx_duet import save

def plan():
    return {n:dataclasses.replace(t,script="mx_jxcal2.py",files=t.files+("mx_jxcal.py",))
            for n,t in cal.plan().items()}
if __name__=="__main__":
    cal.save=save
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="sensor":cal.common(out)
    elif k=="summary":result(dict(transfer_train=4019471,summary={r:json.loads((dep(r)/"result.json").read_text())for r in (*cal.ROLES,"sensor")}))
    else:cal.train_control(k,out)
