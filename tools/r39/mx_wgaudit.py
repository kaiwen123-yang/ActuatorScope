"""Consistency checks for early scheduling, analytic directional derivative and recovered motion reductions."""
from mx_wgtrial import (GRID,NAMES,EARLY,READ,tag,DIR,Task,verify,export,result,latent,Path,os,sys,np,json)
from wg_decision import PRE,measure
from wg_world import check,load,model,scenarios,single
from wg_paths import (basis,unit,norm,prefix,sw_sample,bundle,aim,load_control,weigh,plant,replay_horizon)
from dx_phase import NOISE
from mx_qxscore import scorevals
import csv
FE=(4250031,52,1)
def test(r,i,h,m,ws,net):
    w=ws[h][0];a,d=prefix(sw_sample(r,i),r,i,m,w)
    g=single(d,net)[0]
    base=model(a,d,g);u=scenarios(base);v=[bundle(u[k])for k in (0,3,4)]
    V=[];H=[];Z=[]
    for q in v:
        x,p=measure(q["w"])
        V.append(x);H.append(p);Z.append(unit(aim(a,d,[q],span="late").ravel()))
    pairs=[(0,1),(0,2),(1,2)]
    costs=np.array([norm(Z[j]-Z[k])**2 for j,k in pairs])
    assert costs.sum()>1.e-10
    costs/=costs.sum()
    J=0.
    for w0,(j,k)in zip(costs,pairs):
        x=V[j]-V[k]
        J+=2*w0*(x@(H[j]-H[k]))/(24.+x@x)
    assert J.shape==(96,)
    def loss(e,z):
        x=[(replay_horizon(q["w"],e*z,trace=True)["history"][300:500:50,12:18]/NOISE[6:]).ravel()for q in v]
        return sum(c*np.log1p(np.mean((x[j]-x[k])**2))for c,(j,k)in zip(costs,pairs))
    rows=[]
    for seed in (63011,63012,63013):
        z=unit(np.random.default_rng(seed).normal(size=96))
        tape=basis()@z.reshape(16,6);derivative=z@J
        v0=loss(0.,tape)
        for e in (1.e-5,1.e-6,3.e-7,1.e-7,3.e-8,1.e-8,1.e-9):
            L,R=loss(-e,tape),loss(e,tape)
            central=(R-L)/(2.*e)
            rows.append(dict(root=r,parent=i,history=h,seed=seed,step=e,derivative=derivative,central=central,
                    left=(v0-L)/e,right=(R-v0)/e,normalized=abs(central-derivative)/max(1.,abs(central),abs(derivative))))
    plant.robot.cache_clear()
    return rows
def run(out):
    p=verify(DIR/"wgfinal/final")
    with open(p/"motion.csv")as f:motion=list(csv.DictReader(f))
    with open(p/"ramp_control.csv")as f:table=[q for q in csv.DictReader(f)if q["group"]=="all"]
    z=[];values=[];deltas=[]
    for r,i in GRID:
        k=tag(r,i)
        with np.load(verify(DIR/"wgtrial"/k)/"ready.npz")as d:
            # Independent arithmetic: pad the second action to 49 time instants before addition.
            x=d["u"]+np.pad(d["z"],((0,0),(0,0),(10,0),(0,0)))
            z.append(abs(x).max((-2,-1)))
            deltas.extend((float(g),r,i,j)for j,g in enumerate(d["gap"]))
        v=verify(DIR/"wgtrial"/("v"+k))
        values.append(np.load(v/"actual.npz")["y"])
    y=np.stack(values);z=np.stack(z)
    v=scorevals(y,y[:,:,:,:1]);matches=0;gap=[]
    for t in motion:
        j=NAMES.index(t["method"])
        gap.append(abs(float(t["dose_mrad"])-1000.*z[:,:,j].mean()))
    assert max(gap)<1.e-10
    for t in table:
        j=NAMES.index(t["method"])
        for f in ("task","joint","large","over5","effort"):
            assert int(t[f])==v[f][:,j].sum()
            matches+=1
    assert len(motion)==len(table)==27
    delta,r,i,h=max(deltas)
    assert (r,i,h)==FE and sum(g>.01 for g,*_ in deltas)==1
    m=load_control(["fuse"]);w=weigh()
    checks=[check(4250009,n,m,w[0][0])for n in (1,3)]
    rows=test(r,i,h,m,w,load("joint"))
    original=next(x["normalized"]for x in rows if x["step"]==1.e-7 and x["seed"]==63011)
    assert abs(original-delta)<1.e-6
    export(out/"finite.csv",rows)
    result(dict(mechanical_fields=matches,dose_checks=len(gap),max_dose_error=max(gap),fd_cases=len(deltas),fd_above_01=1,
      slope_gap=abs(original-delta),static_equivalence=max(max(x[0].values())for x in checks),
      pre_switch_gap=max(x[1]for x in checks),exposure=min(x[2]for x in checks)))
def plan():
    files=PRE+("mx_wgfinal.py","mx_wgsummary.py","mx_wgtrial.py",DIR/"wgfinal/final/done.json",
          *tuple(DIR/"wgtrial"/(p+tag(r,i))/"done.json"for r,i in GRID for p in ("","v")))
    return {"check":Task("mx_wgaudit.py",files=files)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
