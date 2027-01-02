"""Freeze task-aligned informative motions and the updates on their own packet histories."""
from mx_tadplan import F,DIR,TOP,Task,tag,verify,dep,result,export,Path,np,json,os,sys,SPEC
from tae_control import network,batch,pack,ACTIONS,plant
ROOTS=(4980031,4980032)
POP=tuple((r,i)for r in ROOTS for i in range(96))
FILES=F+("mx_tadplan.py","mx_taeplan.py","mx_taeexec.py","tae_control.py","tae_information.py",
        DIR/"tygrade/summary/done.json",DIR/"taaudit/summary/done.json",TOP/"experiments/r39/tae_design.md")
def plan():
    q={tag(r,i):Task("mx_taeplan.py",(r,i),files=FILES) for r,i in POP}
    q["summary"]=Task("mx_taeplan.py",("summary",),tuple(q))
    return q
def generate(r,i,group="dev",spec=SPEC):
    nets=network();items=[]
    for h,rep,den in spec:items.append(batch(r,i,h,den,rep,nets,group))
    plant.robot.cache_clear()
    z=pack(items)
    assert all(np.isfinite(x).all()for x in z.values())
    if len(spec)==8:
        for j in (0,1,4,5):
            np.testing.assert_array_equal(z["wire"][j,::2],z["wire"][j+2,::2])
            np.testing.assert_array_equal(z["wire"][j,:,:30],z["wire"][j+2,:,:30])
            np.testing.assert_array_equal(z["choice"][j],z["choice"][j+2])
    return z
def report(out):
    data=[]
    for r,i in POP:
        with np.load(dep(tag(r,i))/"action.npz")as f:data.append({k:f[k]for k in ("report","choice","times")})
    arr=pack(data);v=arr["report"].reshape(-1,len(ACTIONS),10)
    idx=arr["choice"].reshape(-1,2)
    vv=np.concatenate([v,v[np.arange(len(v))[:,None],idx]],1)
    t=arr["times"].reshape(-1,1+2*len(ACTIONS))*1.e3
    stats=[]
    for j,k in enumerate((*ACTIONS,"tracking","active")):
        a=vv[:,j]
        stats.append(dict(action=k,n=len(v),tracking=int((idx[:,0]==j).sum())if j<len(ACTIONS)else "",
            active=int((idx[:,1]==j).sum())if j<len(ACTIONS)else "",accepted=int(a[:,0].sum()),expected_mm=a[:,1].mean(),
            mean_urad=a[:,2].mean()*1.e6,target_improvement=a[:,3].mean(),objective_improvement=a[:,4].mean(),
            declines=int((a[:,3]<-1.e-8).sum()),early_sum_mrad2=a[:,8].mean()*1.e6))
    clock=[]
    for k,u in (("prepare",t[:,0]),("masked",t[:,1::2].ravel()),("read",t[:,2::2].ravel())):
        clock.append(dict(stage=k,n=len(u),ms50=np.median(u),ms95=np.quantile(u,.95),within275=int((u<=275).sum())))
    export(out/"predicted.csv",stats);export(out/"time.csv",clock)
    result(dict(n=len(POP),cases=len(idx),changed=int((idx[:,0]!=idx[:,1]).sum()),
       preference_gain_min=float((vv[:,-1,3]-vv[:,-2,3]).min())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        r,i=map(int,sys.argv[1:]);v=generate(r,i)
        np.savez(out/"action.npz",**v)
        result(dict(root=r,i=i,number=len(SPEC),peak=float(abs(v["wire"]).max())))
