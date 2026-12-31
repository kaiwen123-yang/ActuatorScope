"""Same-budget, wide pose and path solver. Compare local action maps, not different optimizers."""
import json,time,os,sys
from zl_path import (linearize,learned,grid,score,choose,direction,models,PATH_FILES,sw_sample,
    load_control,weigh,ensemble,reconstruct,plant,sim,episode,wrap,support,derive,matrix,PEAK,label)
from zl_tangent import cost,rows,tostatic
from mx_zlfit import SEEDS,design,tensors,torch
from zk_solve import nominal,old,joint_contact
from mx_zkcontrol import tag,adjust
from mx_qxscore import tables
from qx_stats import export
from mx_flow import DIR,Task,verify,dep,result
from pathlib import Path
import numpy as np
ROOTS=(4090031,4090032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
SCHEMES=("hold","nr","state_broad","net_broad","guard","nodual","gru","rank_only","direction_only","optimistic","priced")
SELECTABLE=(1,2,3,4)
FILES=PATH_FILES+("mx_zkcontrol.py","mx_qxscore.py","qx_stats.py",
                  *tuple(DIR/"zlfit"/label("gru",j)/"done.json"for j in SEEDS))
class GRule:
    def __init__(self,d,raw,W,nets):
        self.source=tostatic(d);self.v=raw["trace"];self.nets=nets
        dd=dict(self.source,virtual=self.v[None,None,None],moves=np.zeros((1,1,39,6)))
        self.base=self.forecast(self.v[None],np.zeros((1,39,6)))[0]
        w=torch.tensor(rows(self.base),dtype=torch.float32)
        grads=[]
        # Independent replicas select one objective row each. Only the second slot is differentiated.
        for net,s in self.nets:
            h,p,v,m=tensors(design(dd,s),"cpu")
            V=v.expand(30,1,2,-1,-1).clone().requires_grad_()
            M=m.expand(30,2,-1,-1).clone().requires_grad_()
            a=net(h.expand(30,-1,-1,-1),p.expand(30,-1,-1),V,M)
            dv,dm=torch.autograd.grad((a[:,0,1]*w).sum(),(V,M))
            grads.append(dv[:,0,1].reshape(30,-1).numpy()@W.reshape(-1,234)+dm[:,1].reshape(30,-1).numpy())
        self.approx=dict(raw,G=matrix(np.mean(grads,0)),y=np.r_[cost(self.base),raw["y"][-1]])
    @torch.no_grad()
    def forecast(self,v,u):
        dd=dict(self.source,virtual=np.concatenate([self.v[None],v])[None,None],
                moves=np.concatenate([np.zeros((1,39,6)),u])[None])
        return np.mean([net(*tensors(design(dd,s),"cpu")).numpy()[0,0,1:]for net,s in self.nets],0)
def setup():
    return load_control(["fuse"]),weigh(),ensemble("joint"),[models(k)for k in ("tangent","nodual","gru")]
def plan_seat(a,d,ob,readers,nr):
    w,p=reconstruct(a,d,ob);past=support(a,d);raw,G=linearize(w)
    lift,net,_=learned(w,p,raw,G,readers[0]);zero,other,_=learned(w,p,raw,G,readers[1])
    gru=GRule(p,raw,G,readers[2])
    opts=[([raw],lift,"physics"),([net],lift,"net"),([raw,net],lift,"both"),
          ([raw,other],zero,"both"),([raw,gru.approx],gru,"both"),([raw],lift,"both"),([raw,net],lift,"physics")]
    moves=[np.zeros_like(nr),nr];quality=[0.,0.];cache={}
    for group,b,mode in opts:
        ray=direction(group,past,a.geom,a.ref["qr"][25:],width=5.,axis=.45)
        k=ray.tobytes()
        if k not in cache:cache[k]=grid(w,ray)
        trial=cache[k]
        if trial is None:mv=np.zeros_like(nr);g=0.
        else:
            u,v=score(b,raw,past,trial);mv,g,_=choose(ray,trial,u,v,mode)
        moves.append(mv);quality.append(g)
    # Common menu scoring: the two selectors only inspect the four prespecified rules.
    mv=np.stack(moves);s=[sim(w,u,log=True)for u in mv]
    from zk_forecast import wave
    tr=np.stack([wave(q["h"],w["args"][4])for q in s])
    x,y=score(lift,raw,past,(mv,np.stack([q["y"]for q in s]),tr))
    v=np.maximum(x,y);ids=np.array([0,*SELECTABLE])
    feasible=(v[:,:2].max(1)<-1.e-7)&(v[:,2:].max(1)<=1.e-7)
    best=ids[np.argmax(-y[ids,1])]
    safe=ids[np.argmax(np.where(feasible,-v[:,1],0.)[ids])]
    return dict(move=mv,pick=np.array([best,safe]),proxy=x,corrected=y)
def propose(r,i,m,w,nets,models0,subset=False):
    s=sw_sample(r,i);results=[]
    for est in w:
        a,d,q=nominal(s,m,est[0],r,i)
        nr,_=old(a,q,m)
        t=plan_seat(a,d,nets,models0,nr)
        results.append(dict(**t,cmd=d["cmd"]))
    plant.robot.cache_clear()
    return {k:np.stack([v[k]for v in results])for k in results[0]}
def generate(r,i,out):
    v=propose(r,i,*setup());assert all(np.isfinite(z).all()for z in v.values())
    np.savez(out/"sealed.npz",**v);result(dict(root=r,i=i,methods=SCHEMES))
def execute(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    d=dict(np.load(dep(tag(r,i))/"sealed.npz"))
    v=[];calls=0
    for j,w in enumerate(ws):
        cells=[]
        for rep in (0,1):
            for sub in (2,4):
                saved={};row=[]
                for z in d["move"][j]:
                    key=z.tobytes()
                    if key not in saved:
                        q=episode(s,m,w[0],r,i,z=wrap(z),rep=rep,sub=sub)
                        if sub==2:np.testing.assert_array_equal(q["cmd"][:25],d["cmd"][j])
                        if not saved:prior=q["cmd"][:25]
                        np.testing.assert_array_equal(q["cmd"][:25],prior)
                        saved[key]=q["y"];calls+=1
                    row.append(saved[key])
                row.extend([row[t]for t in d["pick"][j]]);cells.append(row)
        v.append(cells)
    assert np.isfinite(v).all();np.savez(out/"actual.npz",y=v)
    result(dict(root=r,i=i,calls=calls))
def grade(out):
    y=[];calls=0;dx=[];real=[]
    for r,i in GRID:
        j=tag(r,i);p=dep("act"+j)
        a=np.load(p/"actual.npz")["y"];y.append(a);calls+=json.loads((p/"result.json").read_text())["calls"]
        with np.load(dep(j)/"sealed.npz")as z:dx.append(np.stack([z["proxy"],z["corrected"]],1))
    y=np.stack(y);d=np.stack(dx)
    names=list(SCHEMES)
    pairs=[("guard",k)for k in ("nr","state_broad","net_broad","rank_only","direction_only","gru","nodual")]
    pairs.extend([("net_broad","state_broad"),("priced","optimistic")])
    a=tables(out,"trial",y,names,pairs,dict(all=list(range(1,9)),deployed=list(SELECTABLE),
           base=[1,2],learned=[3,4]))
    witness=[];report=[]
    for k,t in enumerate(names):
        gain=y[:,:,:,0,1]-y[:,:,:,k,1]
        ok=joint_contact(y[:,:,:,k],y[:,:,:,0])
        for j in np.flatnonzero(a["joint"][:,k]):
            witness.append(dict(root=GRID[j][0],parent=GRID[j][1],method=t,min_gain=gain[j].min(),large=int(a["large"][j,k])))
        report.append(dict(method=t,n=144,first=int(ok["joint"][:,0,0].sum()),joint=int(a["joint"][:,k].sum()),
                first4=int(ok["joint"][:,0].all(1).sum()),any_cell=int(ok["joint"].any((1,2)).sum())))
    if witness:export(out/"witness.csv",witness)
    export(out/"drop.csv",report)
    adjust(out,"l3");result(dict(n=len(y),roots=ROOTS,methods=SCHEMES,calls=calls,logical=144*12*9))
def plan():
    tasks={}
    for r,i in GRID:
        k=tag(r,i)
        tasks[k]=Task("mx_zltrial.py",("prepare",r,i),files=FILES)
        tasks["act"+k]=Task("mx_zltrial.py",("execute",r,i),(k,))
    tasks["summary"]=Task("mx_zltrial.py",("grade",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="grade":grade(out)
    else:dict(prepare=generate,execute=execute)[k](int(sys.argv[2]),int(sys.argv[3]),out)
