"""Seal forecasts and channel-wise calibration without opening either new evaluation label set."""
from of_response import *
from mx_ofdata import ROOTS,load_b
from mx_ofcases import HIST,TRACK,FOCUS
from mx_nrcost import COST_SRC,forecast
from mx_flow import verify
RISK_SIG=OF_TRAIN+COST_SRC+("mx_nrcost.py","mx_offit.py","mx_ofdata.py","mx_ofcases.py",
    *(DIR/g/"summary/done.json"for g in ("offit","ofdata","ofcases","nrcost")))
REFERENCES=("lh","parts","blend","physics")
CAND=(*REFERENCES,*NETS,"reserve")
def read(tag):
    if tag=="cal":return load_data(tag)
    if tag.startswith("m"):return dict(np.load(verify(DIR/"ofcases"/tag)/"legal.npz"))
    return load_b(int(tag))
def prior_effect(d):
    inp=inputs(d,"parts")
    val=[infer(d,*load_net("parts",j),inp)for j in SEEDS]
    r=np.mean([v["quant"]for v in val],0)
    base=d["values"][:,:1,6:18]
    delta=(base**2+r[...,0]+r[...,1]).clip(0.)**.5-base
    return np.mean([v["prob"][...,2]for v in val],0),np.concatenate((delta,r[...,2]+r[...,3]),-1)
def statistic(p):
    # A monotone severity premium on the estimated probability of a large rise.
    return p[...,3]+1.15*p[...,4]
def predict(tag,out):
    setup(46100);d=read(tag);res={}
    res["lh"]=forecast(d,"lh");res["blend"]=.75*forecast(d,"motor")+.25*res["lh"]
    res["parts"],res["val_parts"]=prior_effect(d)
    res["physics"]=(physical(d)>DRY)*1.;res["val_physics"]=physical(d)
    for k in NETS:
        p=estimate(d,[restore(k,j)for j in OF_SEEDS])
        res[k]=statistic(p["prob"]);res["val_"+k]=p["amount"][...,1]
        if k=="joint":
            res.update(range80=p["amount"],dist=p["prob"],switch=p["switch"])
    res["reserve"]=res["joint"]
    active=d["gain"]>0.
    for name,z in res.items():assert np.isfinite(z).all(),name
    save(out/"pred.npz",**res,active=active)
    result(dict(tag=tag,n=len(active)))
def matched(v,mask,limit):
    # Worst allowable count at a strict cutoff; tied probabilities stay together.
    neg=np.sort(np.broadcast_to(v[:,None],mask.shape)[mask])[::-1]
    assert 0<=limit<=len(neg)
    return float(neg[limit])if limit<len(neg)else -1.
def calibrate(out):
    d=dict(np.load(dep("cal")/"pred.npz"));y=changes(load_data("cal",True))
    old=json.loads((verify(DIR/"nrcost/summary")/"result.json").read_text())
    assert old["blend"]=="motor_75"
    fixed=dict(lh=.32,parts=.32,blend=old["settings"]["motor_75"]["cut"],physics=.5)
    cut={k:[]for k in CAND};rows=[]
    for j in range(24):
        neg=(y[...,j]<=DRY)&d["active"][:,None]
        ref=int(((d["lh"][:,None,:,j]>.32)&neg).sum())
        for k in CAND:
            budget=int(ref*(.83 if k=="reserve"else .95))
            z=d[k][...,j]
            th=fixed[k]if k in fixed else matched(z,neg,budget)
            alarm=int(((z[:,None]>th)&neg).sum())
            if k not in fixed:assert alarm<=budget
            cut[k].append(float(th))
            rows.append(dict(method=k,channel=j,other=int(neg.sum()),reference=ref,cut=th,alarms=alarm))
    export(out/"cuts.csv",rows)
    result(dict(root=4050012,thresholds=cut,primary="joint",margin=.95,second=.83))
def plan():
    for g in ("offit","ofcases","ofdata"):verify_graph(g,True)
    tags=("cal",*(str(r)for r in ROOTS),"m0","m1","m2")
    jobs={t:Task("mx_ofrisk.py",(t,),files=RISK_SIG)for t in tags}
    jobs["summary"]=Task("mx_ofrisk.py",("summary",),tuple(jobs),files=RISK_SIG)
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":calibrate(out)
    else:predict(sys.argv[1],out)
