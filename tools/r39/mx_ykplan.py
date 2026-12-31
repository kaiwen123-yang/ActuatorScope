"""Plan from the actual branch, one legal history at a time. Original references remain independent."""
from mx_ykforecast import (F,ORDER,POP,ROOTS,tag,history,read,DIR,verify,
    dep,result,Task,Path,np,json,os,sys,export)
from mx_ykstress import N,key,profile,initialize
from mx_ykbase import DENS,REFS,collect,packseq,sw_sample,plant,record
from yl_policy import fields
from yc_solve import T,envs,backtrack,recheck,normalize
from jx_state import setup
STATIC=("physics","joint","coarse","conservative","no_model","no_metric")
SPECIAL=("historical","match_three","match_none","old_meter","blind","small","zero")
POL=(*STATIC,*ORDER,*SPECIAL)
S=F+("mx_ykplan.py","mx_ykstress.py","yl_policy.py","yh_policy.py","yc_solve.py","wa_solver.py","zu_core.py",
      DIR/"ykforecast/summary/done.json",DIR/"ykstress/summary/done.json",
      *(DIR/"ykforecast"/k/"done.json"for k in ORDER))
def revise(d,p):
    r=d.copy()
    for k,v in p.items():r["joint_"+k]=v
    return r
def sensor(name,d,new):
    if name in ("physics","old_meter","no_model"):return d["K"][:,49:]
    if name in STATIC:return d["joint_M"]
    if name in ORDER:return new[name]["M"]
    return new["none"if name=="match_none"else"three"]["M"]
def action(d,new,geo,states,base):
    alpha=dict(base);notes=[]
    for k in (*ORDER,"historical"):
        updated=revise(d,new["three"if k=="historical"else k])
        if k=="historical":updated["past"]=d["past_est"]
        a,b=fields(updated,geo,"coarse")
        w,proof=backtrack(states,d["past"],a)
        alpha[k]=w;notes.append(np.r_[b,proof])
    both,_=normalize(states,d["past"],[alpha["three"],alpha["none"]])
    alpha.update(match_three=both[0],match_none=both[1],old_meter=alpha["three"],blind=alpha["three"],zero=alpha["three"]*0.)
    short=alpha["three"]*.36
    if short.any()and not recheck(states,d["past"],(T@short).reshape(39,6))[0]:short=alpha["three"]
    alpha["small"]=short
    x=np.stack([alpha[k]for k in POL])
    measured=np.stack([sensor(k,d,new).astype(float)@alpha[k]for k in POL])
    assert not measured[:,:6].any()and abs(x@T.T).max()<=.00080001
    return dict(alpha=x,M=measured,stats=np.stack(notes))
def process(r,i):
    setup(66932);m,weights,n=initialize()
    d=history(r,i);d.update(profile(r,i));online=read(r,i);s=sw_sample(r,i);rows=[];errors=[]
    for h,w in enumerate(weights):
        levels=[]
        for l,den in enumerate(DENS):
            a,u=collect(s,m,w[0],r,i,den)
            x={k:q[l,h]for k,q in d.items()if k!="arrivals"}
            np.testing.assert_array_equal(x["cmd"],u["cmd"])
            v,c,p,geo,*_=record(a,u,n);states=envs(v,x);base={}
            for k in STATIC:base[k]=backtrack(states,p,fields(x,geo,k)[0])[0]
            cases=[]
            for rep in (0,1):
                z={k:{t:r[l,rep,h]for t,r in f.items()}for k,f in online.items()}
                cases.append(action(x,z,geo,states,base))
            for name in (*STATIC,"none"):
                j=POL.index(name)
                errors.append(float(abs(cases[0]["alpha"][j]-cases[1]["alpha"][j]).max()))
            levels.extend(cases)
        rows.append(packseq([levels[j]for j in (0,2,1,3)]))
    plant.robot.cache_clear()
    q=packseq(rows);z=abs(q["alpha"]@T.T).max(-1)
    assert abs(z[:,:,POL.index("match_three")]-z[:,:,POL.index("match_none")]).max()<1.e-11
    # Different suffix draws are represented twice, even for the no-observation method. Check the expected invariance.
    gap=max(errors);assert gap<1.e-5,gap
    return q,gap
def asset(r,i):
    return DIR/"ykbase"/tag(r,i)/"done.json",DIR/"ykstress"/key(POP.index((r,i))//N*N)/"done.json"
def plan():
    q={tag(r,i):Task("mx_ykplan.py",(r,i),files=S+asset(r,i))for r,i in POP}
    q["summary"]=Task("mx_ykplan.py",("summary",),tuple(q));return q
def report(out):
    p=packseq([dict(np.load(dep(tag(r,i))/"plans.npz"))for r,i in POP])
    z=p["alpha"]@T.T;size=abs(z).max(-1)
    gap=max(json.loads((dep(tag(r,i))/"result.json").read_text())["gap"]for r,i in POP)
    a=z[:,:,:,POL.index("none")];rows=[]
    for j,k in enumerate(POL):
        alt=z[:,:,:,j]
        rows.append(dict(method=k,n=int(size[...,j].size),issued=int((size[...,j]>1.e-9).sum()),
            mean_mrad=float(size[...,j].mean()*1000.),distance_mrad=float(abs(alt-a).max(-1).mean()*1000.),
            changed_conditions=int((abs(alt-a).max(-1)>1.e-9).sum()),changed_future=int((abs(alt[:,:,:2]-alt[:,:,2:]).max(-1)>1.e-9).sum())))
    export(out/"policy.csv",rows);v=p["stats"]
    result(dict(n=len(POP),total=int(size.size),methods=len(POL),valid=int(v[...,1].sum()),qp=int(v[...,1].size),
              max_mrad=float(size.max()*1000.),gap=gap))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i=map(int,sys.argv[1:]);q,g=process(r,i)
        np.savez(out/"plans.npz",**q);result(dict(r=r,i=i,gap=g))
