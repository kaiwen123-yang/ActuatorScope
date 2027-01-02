"""Intervene only in shaper coordinates. Development diagnosis on the locked TDD predictions."""
from mx_tddplan import (F,DIR,TOP,Task,job,POP,GROUP,verify,dep,result,export,Path,os,sys,json,np,pack)
from mx_tddscore import METHODS
from tdd_wave import virtual,closed,commands,real,metrics,TYPE,LABELS
from tda_tangent import model_vector,forecast_native,schedule_open,material,context,plant,prediction,noise
from tl_plant import hidden_profile,system
from dx_plant import BASE,Device
from dx_hidden import hidden_fn
from dx_rate import TOL
from tc_score import paired
SEGMENTS=(("delay",25,31),("bandwidth",31,37),("limit",49,55),("dead",55,61),("skew",61,67))
SHAPE=np.r_[25:37,49:67]
NAMES=("initial","transfer","without_shape","shape_alone","without_dead","dead_alone","only_MG","MG_retrained")
def variant(z):
    a=z[METHODS.index("initial")]
    b=z[METHODS.index("transfer")]
    def merge(old,new,ix):
        out=old.copy();out[ix]=new[ix]
        return out
    return [a,b,merge(b,a,SHAPE),merge(a,b,SHAPE),merge(b,a,slice(55,61)),merge(a,b,slice(55,61)),
            merge(a,b,slice(0,7)),z[METHODS.index("mass_gain")]]
def witness(tr,profile,g,r,i,cmd,other=False):
    params,delay=hidden_profile(r,i,profile)
    if other:
        counterpart,delay=hidden_profile(r+105,i,profile)
        params[2]=counterpart[2];params[5:8]=counterpart[5:8]
    sys=Device(tr.q0,tr.delta,tr.mass,(params,delay),2)
    if profile not in ("memory","rate","play"):sys.fn=hidden_fn(profile)
    a=np.repeat(cmd,50,0)
    start=sys.step(a[:100],tr.e[:100])
    sys.args[0][30:36]*=g
    z=np.vstack((start,sys.step(a[100:],tr.e[100:])))
    return z
def one(r,i,f,group="dev"):
    checks=[];e=[];angles=[]
    for h in (0,1):
        tr,profile,gain=material(r,i,"brake",h,group)
        d,co=context(r,i,h,2,case=group,cut=10)
        assert not abs(d.cmd[:10]-d.q).max()
        ref=witness(tr,profile,gain,r,i,d.cmd)
        twin=witness(tr,profile,gain,r,i,d.cmd,True)
        np.testing.assert_array_equal(ref[:501,:32],twin[:501,:32])
        y=ref[:501:50,np.r_[12:18,24:30]]+noise(r,i,48)[:11]
        np.testing.assert_array_equal(y,f["prefix"][h])
        motion=abs(ref-twin)
        torque=motion[500:2400:50,32:38].mean()*1000.
        vel=motion[500:2400:50,18:24].mean()*1000.
        force=motion[500:2400:50,89].mean()
        assert torque>1.e-8
        checks.append([float(motion[:501,:32].max()),torque,vel,force])
        q=variant(f["z"][h])
        params=model_vector(d.geo,q[0],2)
        t=forecast_native(params,co,schedule_open(d.cmd),0,job=72,refresh=3)
        G=t["H"]/TOL[None,:,None]
        assert abs(G[:10,:,SHAPE]).max()<1.e-10
        figures=[]
        for k,a,b in SEGMENTS:
            v=G[:,:,a:b]
            figures.append([np.linalg.norm(v[:n])for n in (10,11,18,24,32)])
        angles.append(figures)
        wire=[*commands(d,r,i),*(closed(r,i,h,group,d,k)for k in (0,1))]
        truths=np.stack([real(r,i,h,group,d,v)[0]for v in wire])
        pred=[]
        for k,z in zip(NAMES,q):
            if k in ("initial","transfer","MG_retrained"):
                idx=METHODS.index(k if k!="MG_retrained"else "mass_gain")
                out=f["y"][h,idx]
            else:
                acts=[*wire[:3],*(virtual(d,co,z,j)[0]for j in (0,1))]
                out=np.stack([prediction(d,co,z,u,False)for u in acts])
            pred.append(out)
        e.append(np.stack(pred)-truths[None])
    plant.robot.cache_clear()
    e=np.stack(e,1)
    v=np.stack([metrics(e[:,:,idx])[0]for idx in ((0,1,2),(0,3,4))])
    return dict(witness=np.asarray(checks),grad=np.stack(angles),metrics=v)
def run(r,i):
    with np.load(verify(DIR/"tddplan"/job(r,i))/"plans.npz")as f:pred={k:f[k]for k in ("prefix","y","z")}
    a=pack([one(r,i+l,{k:t[l]for k,t in pred.items()})for l in range(GROUP)])
    with np.load(verify(DIR/"tddscore"/job(r,i))/"score.npz")as u:
        y=u["metrics"]
    gap=float(abs(a["metrics"][:,:,:2]-y[:,:,:2]).max())
    assert gap<1.e-10,gap
    return a,gap
def plan():
    f=F+("mx_tdf.py","mx_tddplan.py","mx_tddscore.py",TOP/"experiments/r39/tdf_design.md",
         DIR/"tddscore/summary/done.json")
    d={job(r,i):Task("mx_tdf.py",(r,i),files=f+tuple(DIR/g/job(r,i)/"done.json"for g in ("tddplan","tddscore")))for r,i in POP[::GROUP]}
    d["summary"]=Task("mx_tdf.py",("summary",),tuple(d));return d
def report(out):
    rows=[];checks=[]
    for r,i in POP[::GROUP]:
        p=dep(job(r,i))
        with np.load(p/"mechanism.npz")as v:rows.append(dict(v))
        checks.append(json.loads((p/"result.json").read_text()))
    v={k:np.concatenate([z[k]for z in rows])for k in rows[0]}
    x=v["witness"];g=v["grad"];Y=v["metrics"]
    witness=[];grad=[];scores=[];tests=[];root,i=np.array(POP).T
    for j,k in enumerate(("shaft_mNm","speed_mrad_s","reaction_N")):
        a=x[:,:,j+1]
        witness.append(dict(channel=k,n=len(a),histories=a.size,difference=a.mean(),
                  lower_bound=.5*a.mean(),lower10=np.quantile(.5*a.mean(1),.10),median=np.median(.5*a.mean(1))))
    for j,(name,*_)in enumerate(SEGMENTS):
        for l,step in enumerate((10,11,18,24,32)):
            a=g[:,:,j,l]
            grad.append(dict(block=name,cut=step,n=len(g),zero=int((a<1.e-10).sum()),histories=a.size,
                         min=a.min(),median=np.median(a),maximum=a.max()))
    for l,label in enumerate(("P1","P2")):
        for j,k in enumerate(NAMES):
            for t,name in enumerate(TYPE):
                w=Y[:,l,j,t]
                scores.append(dict(policy=label,method=k,kind=name,n=len(w),**dict(zip(LABELS,w.mean(0)))))
                if j<2:continue
                for col in ("shaft_mNm","load_N"):
                    for base in ("transfer","initial"):
                        c=LABELS.index(col);d=Y[:,l,NAMES.index(base),t,c]-w[:,c]
                        tests.append(dict(policy=label,method=k,reference=base,kind=name,metric=col,
                                **paired(d,np.arange(len(d)),root,True)))
    for name,a in (("evidence",witness),("jacobian",grad),("control",scores),("pairs",tests)):
        export(out/(name+".csv"),a)
    result(dict(n=len(POP),pairs=x.shape[0]*x.shape[1],gap=float(x[:,:,0].max()),
         max_static_gradient=float(g[:,:,:,0].max()),replay=max(z["gap"]for z in checks)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        a,g=run(*map(int,sys.argv[1:]))
        np.savez(out/"mechanism.npz",**a);result(dict(gap=g))
