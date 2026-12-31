"""Ten complete closed-loop measurement suffixes on each physical system. Score from the first command."""
from mx_yvplan import *
from zk_io import episode,load_control,weigh
from zk_solve import wrap
from yc_feedback import evaluate
LABELS=("hold","wa",*METHODS)
REPS=10
SOURCE=F+("mx_yvexec.py","yc_feedback.py","dx_contactctl.py","dx_phase.py","zk_io.py","jx_episode.py",
      DIR/"yvplan/summary/done.json")
def branch(r,i,d,models,reps=REPS):
    s=sw_sample(r,i);m,weights=models
    calls=0;identity=0.;lead=0.;allrows=[];free=[];prefix=[]
    for h,w in enumerate(weights):
        M=d["raw"][h].astype(float)
        cases=(d["alpha"][h]@T.T).reshape(len(METHODS),39,6)
        for rep in range(reps):
            for den in (2,4):
                value=[];wire=None;memo={};err=[]
                for v in d["ref"][h]:
                    a=episode(s,m,w[0],r,i,0,wrap(v),sub=den,rep=rep);calls+=1
                    if wire is None:wire=a["cmd"]
                    if den==2:np.testing.assert_array_equal(wire[:25],d["cmd"][h])
                    lead=max(lead,float(abs(wire[:30]-a["cmd"][:30]).max()))
                    value.append(a["y"])
                for j,(z,H)in enumerate(zip(cases,d["planned"][h])):
                    k=z.tobytes(),H.tobytes()
                    if k not in memo:
                        memo[k]=evaluate(s,m,w[0],r,i,0,den,rep,z,H,M);calls+=1
                    a=memo[k]
                    lead=max(lead,float(abs(wire[:30]-a["cmd"][:30]).max()))
                    if not z.any():identity=max(identity,float(abs(a["y"]-value[0]).max()))
                    err.append(np.sqrt(np.mean((a["cmd"][25:]-wire[25:]-z)**2)))
                    value.append(a["y"])
                allrows.append(value);free.append(err);prefix.append(wire[:25])
    x=np.array(allrows).reshape(3,reps,2,len(LABELS),40)
    z=np.stack(prefix).reshape(3,reps,2,25,6)
    np.testing.assert_array_equal(z,np.broadcast_to(z[:,:1],z.shape))
    assert max(identity,lead)<1.e-9 and np.isfinite(x).all()
    return dict(y=x,error=np.stack(free).reshape(3,reps,2,len(METHODS))),dict(r=r,i=i,calls=calls,lead=lead,
             gap=identity,logical=6*reps*len(LABELS))
def plan():
    q={tag(r,i):Task("mx_yvexec.py",(r,i),files=SOURCE+(DIR/"yvplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_yvexec.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),repeats=REPS,logical=sum(x["logical"]for x in a),calls=sum(x["calls"]for x in a),
                    lead=max(v["lead"]for v in a),gap=max(v["gap"]for v in a)))
    else:
        r,i=map(int,sys.argv[1:]);p=verify(DIR/"yvplan"/tag(r,i))
        d=dict(np.load(p/"locked.npz"))
        v,a=branch(r,i,d,(load_control(["fuse"]),weigh()));np.savez(out/"repeated.npz",**v);result(a)
