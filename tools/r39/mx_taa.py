"""Build independent training and calibration outcomes for complete initial/measurement/continuation interventions."""
from mx_twplan import FILES as TW
from mx_typlan import FILES as TY
from mx_flow import TOP,DIR,Task,dep,verify,result
from pathlib import Path
from qx_stats import export
from taa_control import network,pack,pair_data,np,PREP,SIGHT,DIRECTIONS
import sys,os,json,time
GROUP=8
SPLIT={"fit":(4960011,1536),"cal":(4960021,192)}
FILES=tuple(dict.fromkeys(TW+TY+("taa_control.py","mx_taa.py",DIR/"twexec/summary/done.json",
      TOP/"experiments/r39/taa_design.md")))
def chunks(s):return range(0,SPLIT[s][1],GROUP)
def job(s,i):return s+str(i)
def plan():
    q={job(s,i):Task("mx_taa.py",(s,i),files=FILES) for s in SPLIT for i in chunks(s)}
    q["summary"]=Task("mx_taa.py",("summary",),tuple(q));return q
def process(s,i):
    net=network()
    start=time.monotonic()
    items=[];gap=0.;count=0
    for j in range(i,i+GROUP):
        a,n,g=pair_data(SPLIT[s][0],j,s,net)
        gap=max(g,gap);count+=n;items.append(a)
        print(j,n,g,round(time.monotonic()-start,2),flush=True)
    return pack(items),dict(split=s,i=i,parents=len(items),calls=count,gap=gap,seconds=time.monotonic()-start)
def read(s,lim=None):
    blocks=[]
    for i in list(chunks(s))[:lim]:
        with np.load(verify(DIR/"taa"/job(s,i))/"cases.npz")as f:blocks.append(dict(f))
    return {k:np.concatenate([a[k]for a in blocks])for k in blocks[0]}
def report(out):
    stats=[]
    for s in SPLIT:
        a=[json.loads((dep(job(s,i))/"result.json").read_text())for i in chunks(s)]
        stats.append(dict(split=s,n=sum(q["parents"]for q in a),gap=max(q["gap"]for q in a),
              calls=sum(q["calls"]for q in a),cpu_worker_seconds=sum(q["seconds"]for q in a)))
    export(out/"receipts.csv",stats)
    result(dict(groups=stats,preparations=PREP,cuts=SIGHT,directions=DIRECTIONS))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);s=sys.argv[1]
    if s=="summary":report(out)
    else:
        a,c=process(s,int(sys.argv[2]))
        np.savez(out/"cases.npz",**a);result(c)
