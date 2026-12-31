"""Evaluation only, after all field predictions. Use new common draws with no fitting parents."""
from mx_wapredict import FILES,GROUPS,ZT
from wa_metrics import *
from wa_fields import measured,parts,goals
from wa_solver import unit
from wa_train import SEEDS,MODES
import csv
TAGS=("prior","mix","mean","shuffled",*MODES,"zt","zt_gru")
GF=FILES+tuple(DIR/"wapredict"/k/"done.json"for k in (*MODES,"summary"))+("mx_wagrade.py",)
def loadall(split,d):
    def read(k):
        with np.load(verify(DIR/"wapredict"/k)/(split+".npz"))as f:return f["samples"].astype(float)
    a=suite(d,{k:read(k)for k in MODES})
    for name,k in zip(("zt","zt_gru"),ZT):
        with np.load(verify(DIR/"ztgrade"/k)/(split+".npz"))as f:a[name]=goals(f["G"][:,:,None],d["L"])
    assert tuple(a)==TAGS
    return a
def evaluate(d,bank,Y):
    m={k:score(Q,Y,d["probe"].astype(float))for k,Q in bank.items()}
    # Rearranging scenarios preserves individual channels, including every univariate energy score.
    delta=max(abs(m["joint"][k]-m["shuffled"][k]).max()for k in ("individual","force","rms","peak","channel_brier","projection_all"))
    assert delta<1.e-8,delta
    return m,float(delta)
def grade(k,out):
    d=fields(k);P=loadall(k,d)
    # Real measurements are loaded only after constructing the input-side comparison.
    y=measured(k);Y=goals(y,d["L"])
    assert Y.shape[2]==6
    m,err=evaluate(d,P,Y)
    rows,pairs=comparison(m,splits(k,len(Y)))
    export(out/"scores.csv",rows);export(out/"effects.csv",pairs)
    result(dict(n=len(Y),count=len(rows),pairs=len(pairs),maxerr=err))
def close(out):
    for source in ("scores","effects"):
        allrows=[]
        for k in GROUPS:
            with open(dep(k)/(source+".csv"))as f:allrows.extend(dict(part=k,**r)for r in csv.DictReader(f))
        export(out/(source+".csv"),allrows)
    a=[json.loads((dep(k)/"result.json").read_text())for k in GROUPS]
    result(dict(n=sum(q["n"]for q in a),models=len(TAGS),draws=6,max_gap=max(q["maxerr"]for q in a)))
def plan():
    tasks={z:Task("mx_wagrade.py",(z,),files=GF+parts(z))for z in GROUPS}
    tasks["summary"]=Task("mx_wagrade.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":close(out)
    else:grade(k,out)
