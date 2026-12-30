"""Locked prediction before opening test labels. Paired estimates for independently generated simulated systems."""
from jx_state import *
from mx_jxworld import parts, PARENTS_J, ROOT_J, WORLD_FILES
from dx_altfit import emit_batch
from dx_octfit import FactorNet, OCT_SEEDS, correction_contrasts
from mx_dxoctfit import name_oct
from dx_duoscore import pick_and_check, ridge_predict_d, fixed_prediction
from mx_flow import Task, verify_graph, dep, result
from base39 import export
from scipy.stats import t as student
from pathlib import Path
import json,os,sys

JX_METHODS=("local","physical","ridge_split","previous",*J_KINDS)
JS_FILES=tuple(dict.fromkeys(J_FILES+WORLD_FILES+("mx_jxworld.py","mx_jxfit.py","base39.py",
    DIR/"jxfit/summary/done.json",DIR/"jxworld/summary/done.json")))
JP=(("fuse","gru"),("fuse","plug"),("plug","gru"),("fuse_fx","gru_fx"),("fuse_fx","fuse"),
    ("gru_fx","gru"),*((a,b)for a in ("gru","fuse","fuse_fx")for b in ("ridge_split","previous","local")))
JF=("force_N","shaft_Nm","velocity_rad_s","action_N","next_DU_N","observed_DU_N","observed_EU_N",
    "regret","peak_current_A","committed_N","peak_torque_Nm","both_N","nochange_N","changed_fraction","burden5")
def seeds(m):
    if m=="previous":return OCT_SEEDS
    return J_SEEDS if m in J_KINDS else (0,)

def load_net(m,s):
    if m=="previous":
        net=FactorNet("coupled_pair")
        path=verify(DIR/"dxoctfit"/name_oct("coupled_pair",s))/"weights.pt"
    else:
        net=JointState(m)
        path=verify(DIR/"jxfit"/id_j(m,s))/"net.pt"
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()

def inputs(part,labels=False):
    p=verify(DIR/"jxworld"/part,False)
    with np.load(p/("truth.npz"if labels else"inputs.npz"))as x:return dict(x)

def predict(m,out):
    setup(42100)
    checks=[]
    for s in seeds(m):
        if s:net=load_net(m,s)
        if m=="ridge_split":coef=dict(np.load(verify(DIR/"dxoctfit"/m)/"packet.npz"))
        rows=[];actions=[]
        for i,part in enumerate(parts()):
            d=inputs(part)
            if s:
                a,_,f,g=emit_batch(net,d,i==0);checks.append(g)
            elif m=="ridge_split":a,f=ridge_predict_d(d,m,coef)
            else:a,f=fixed_prediction(d,m)
            assert np.isfinite(a).all()and np.isfinite(f).all()
            rows.append(a.astype("f"));actions.append(f.astype("f"))
        save(out/f"s{s}.npz",state=np.concatenate(rows),actions=np.concatenate(actions))
    result(dict(method=m,maxgap=max(checks,default=0.),seeds=seeds(m)))

def measures(s,a,y,f,goal):
    e=s-y;q=a-f
    eff=q[:,:,:,2:,0]-q[:,:,:,1:2,0]
    def mag(v):return np.sqrt((v.reshape(*v.shape[:2],-1)**2).mean(-1)).mean(1)
    def contrast(u):
        return correction_contrasts()@u[:,:,20:50].reshape(len(s),8,-1)
    df=contrast(e[...,0])
    scores=pick_and_check(a[...,1:,:],f[...,1:,:],goal)
    return np.stack([mag(e[...,0]),mag(e[...,8:14]),mag(e[...,2:8]),mag(eff),mag(contrast(eff)[:,:4]),
        mag(df[:,12:14]),mag(df[:,14:]),scores[1].mean(1),mag(q[...,1:,4:10]),mag(q[...,0,0]),
        mag(q[...,1:,10:16]),mag(e[:,6:, :,0]),mag(e[:,:2,:,0]),scores[2].mean(1),scores[5].mean(1)],-1)

def groups(v):
    j=np.arange(len(v))
    yield "all",v
    yield "new_family",v[j%4>=2]
    yield "familiar_family",v[j%4<2]
    for i,k in enumerate(("plateau","feedback_sensor","feedback","shifted")):yield k,v[j//4%4==i]
    for i,k in enumerate(("linear","stiffen","spatial")):yield k,v[j//16%3==i]

def grade(out):
    truth=[inputs(k,True)for k in parts()]
    y,f=[np.concatenate([v[k]for v in truth]).astype(float)for k in ("state","response")]
    target=2.*np.concatenate([inputs(k)["act"][...,32]for k in parts()])
    np.testing.assert_array_equal(np.concatenate([v["meta"][:,0,0]for v in truth]),np.arange(PARENTS_J))
    data={};scores=[];trials=[];tests=[];pairs=[]
    assert np.max(abs(measures(y,f,y,f,target)[:,:13]))<1.e-9
    for m in JX_METHODS:
        samples=[]
        for s in seeds(m):
            with np.load(dep(m)/f"s{s}.npz")as a:
                v=measures(a["state"].astype(float),a["actions"].astype(float),y,f,target)
            samples.append(v)
            trials.append(dict(method=m,seed=s,n=len(v),**dict(zip(JF,v.mean(0)))))
        data[m]=np.mean(samples,0)
        for g,x in groups(data[m]):scores.append(dict(group=g,method=m,n=len(x),**dict(zip(JF,x.mean(0)))))
    for a,b in JP:
        for tag,v in groups(data[a]-data[b]):
            if tag not in ("all","new_family"):continue
            for i,k in enumerate(JF[:13]):tests.append((dict(group=tag,method=a,reference=b,metric=k),v[:,i]))
    for row,v in tests:
        h=student.ppf(1-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**row,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h,lower=int((v<0).sum())))
    export(out/"scores.csv",scores);export(out/"seeds.csv",trials);export(out/"pairs.csv",pairs)
    save(out/"parents.npz",**data)
    result(dict(seed=ROOT_J,parents=PARENTS_J,tests=len(tests),methods=JX_METHODS,
        maximum_gap=max(json.loads((dep(k)/"result.json").read_text())["maxgap"]for k in JX_METHODS)))

def plan():
    for k in ("jxfit","jxworld"):verify_graph(k,True)
    jobs={k:Task("mx_jxscore.py",(k,),files=JS_FILES)for k in JX_METHODS}
    jobs["summary"]=Task("mx_jxscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="summary":grade(out)
    else:predict(arg,out)
