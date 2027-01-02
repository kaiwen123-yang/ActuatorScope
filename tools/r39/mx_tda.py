from tda_tangent import case,network,plant,np,UNITS,WEIGHT
from mx_taeplan import FILES,DIR,TOP,Task,verify,dep,result,export,Path,os,sys,json
from tl_plant import pack
SPLITS={"fit":(4892011,1536),"cal":(4892021,192)}
BLOCK=24
FORM=FILES+("mx_taeplan.py","tda_tangent.py","mx_tda.py",
        TOP/"experiments/r39/tda_design.md",DIR/"tygrade/summary/done.json")
def job(s,i):return s+str(i)
def ids(s):return range(0,SPLITS[s][1],BLOCK)
def plan():
    a={job(s,i):Task("mx_tda.py",(s,i),files=FORM) for s in SPLITS for i in ids(s)}
    a["summary"]=Task("mx_tda.py",("summary",),tuple(a));return a
def generate(s,i,count=BLOCK):
    nets=network()
    records=[];peak=0.;quad=0.
    for j in range(i,i+count):
        q,e,g=case(SPLITS[s][0],j,s,nets)
        records.append(q);peak=max(peak,e);quad=max(quad,g)
    plant.robot.cache_clear()
    v=pack(records)
    assert all(np.isfinite(z).all()for z in v.values())
    return v,dict(split=s,n=len(v["feature"]),root=SPLITS[s][0],index=i,max_force_diff_N=peak,gram_error=quad)
def load(s,n=None):
    values=[]
    for i in list(ids(s))[:n]:
        with np.load(verify(DIR/"tda"/job(s,i))/"rows.npz")as f:values.append(dict(f))
    return {k:np.concatenate([q[k]for q in values])for k in values[0]}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);s=sys.argv[1]
    if s=="summary":
        reports=[json.loads((dep(job(s,i))/"result.json").read_text())for s in SPLITS for i in ids(s)]
        export(out/"checks.csv",reports)
        result(dict(n=sum(v["n"]for v in reports),calls=sum(v["n"]*6 for v in reports),
               gram_error=max(v["gram_error"]for v in reports),impulse_N=max(v["max_force_diff_N"]for v in reports)))
    else:
        v,c=generate(s,int(sys.argv[2]));np.savez(out/"rows.npz",**v);result(c)
