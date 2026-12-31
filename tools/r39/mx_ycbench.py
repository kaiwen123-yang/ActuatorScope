"""No new policy is inferred in this job. Counterfactual natural reference under a probe is privileged."""
from mx_ycscene import *
from zk_io import episode,load_control,weigh
from zk_solve import wrap
LABELS=tuple(f"a{t}_{k}"for t in ARMS for k in REFS)+("a2_frozen","a3_frozen")
def access(r,i,t):
    with np.load(verify(DIR/"ycscene"/task(r,i,t))/"causal.npz")as z:
        return z["cmd"],z["references"]
def play(r,i,s,m,w,h,data):
    hats,actions=zip(*data)
    zs=np.concatenate([v[h]for v in actions]+[actions[0][h,4:5]]*2)
    ts=np.r_[np.repeat(ARMS,len(REFS)),2,3]
    assert len(zs)==len(LABELS)
    tab=[];holds=[];calls=0;identity=0.
    for rep in (0,1):
        for den in (2,4):
            records=[];bases={};memo={}
            for t,z in zip(ts,zs):
                t=int(t);a=ARMS.index(t);u=(t,z.tobytes())
                if u not in memo:
                    x=episode(s,m,w,r,i,t,wrap(z),sub=den,rep=rep)
                    memo[u]=(x["y"],x["cmd"]);calls+=1
                y,c=memo[u]
                if den==2:np.testing.assert_array_equal(c[:25],hats[a][h])
                if t not in bases:bases[t]=c
                identity=max(identity,float(abs(c[:30]-bases[t][:30]).max()))
                records.append(y)
            tab.append(np.stack(records));holds.append(np.stack([bases[t]for t in ARMS]))
    assert identity==0.
    return dict(y=np.stack(tab),wire=np.stack(holds),calls=calls,gap=identity)
def run(r,i,out):
    data=[access(r,i,t)for t in ARMS];s=sw_sample(r,i);m=load_control(["fuse"])
    v=packseq([play(r,i,s,m,w[0],h,data)for h,w in enumerate(weigh())])
    assert np.isfinite(v["y"]).all()and v["y"].shape==(3,4,len(LABELS),40)
    np.savez(out/"responses.npz",y=v["y"],wire=v["wire"])
    result(dict(r=r,i=i,calls=int(v["calls"].sum()),identity=float(v["gap"].max())))
def plan():
    jobs={tag(r,i):Task("mx_ycbench.py",(r,i),files=SOURCE+("mx_ycbench.py",DIR/"ycscene/summary/done.json")+
        tuple(DIR/"ycscene"/task(r,i,t)/"done.json"for t in ARMS))for r,i in POP}
    jobs["summary"]=Task("mx_ycbench.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(v),arms=list(ARMS),logical=len(v)*12*len(LABELS),
             calls=sum(x["calls"]for x in v),identity=max(x["identity"]for x in v)))
    else:run(*map(int,sys.argv[1:]),out)
