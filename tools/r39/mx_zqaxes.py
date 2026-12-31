"""Count overlapping channel violations across paired futures, not just mean changes."""
from zq_value import data,sources,ZQ_FILES,joint_contact,DRY
from mx_flow import DIR,result,Task
from qx_stats import export
from pathlib import Path
import numpy as np,os
def calculate(out):
    y=data("dev",True,["y"])["y"]
    rows=[]
    for a in (0,1):
        for k in range(1,10):
            v=y[:,a,:,k];b=y[:,0,:,0];status=joint_contact(v,b)
            task=status["task"].all(1)
            over=((v[:,:,16:]-b[:,:,16:])>DRY).any(1)
            hard=(v[:,:,16:]>1.05*b[:,:,16:]+DRY).any(1)
            for j in range(24):
                rows.append(dict(preparation=a,slot=k,channel=("Irms","Trms","Ipeak","Tpeak")[j//6],axis=j%6+1,
                    parents=len(y),task=int(task.sum()),n=int(over[:,j].sum()),task_n=int((task&over[:,j]).sum()),
                    over5=int(hard[:,j].sum()),task_over5=int((task&hard[:,j]).sum())))
    export(out/"axes.csv",rows);result(dict(n=len(y),rows=len(rows)))
def plan():return {"count":Task("mx_zqaxes.py",files=ZQ_FILES+sources("dev")+("qx_stats.py",))}
if __name__=="__main__":calculate(Path(os.environ["MX_OUT"]))
