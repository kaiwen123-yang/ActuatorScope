"""Sensor permission and time sensitivity of the frozen four-task B; no new fitting."""
from mx_toshift import F,ROOTS,POP,tag,DIR,Task,dep,verify,result,export,np,Path,json,os,sys,TASKS,LENGTH,VARIANTS
from mx_tlgrade import SOURCE,model,seed,unpack,forecast,torch
from scipy.stats import binomtest
NAMES=("nominal","ridge","residual","undirected","coupled","direct","exact","nogain","memoryless","clock_lag")
FILES=tuple(dict.fromkeys(F+SOURCE+("mx_tlgrade.py","mx_toshift.py","mx_tograde.py",DIR/"toshift/summary/done.json",
               *(DIR/"toshift"/tag(r,i)/"done.json"for r,i in POP))))
def block(k,subset=POP):
    rows=[]
    for r,i in subset:
        p=verify(DIR/"toshift"/tag(r,i))
        with np.load(p/(TASKS[k]+".npz"))as f:rows.append({z:f[z]for z in f.files})
    y={k:np.stack([r[k]for r in rows])for k in rows[0]}
    return tuple(torch.from_numpy(y[key]).flatten(0,3)[:,:LENGTH[k]]for key in ("x","prior","physics","y")),y["event"]
@torch.no_grad()
def run(x,p,g,j,nets,clock=False):
    items=[];b=[];conf=[]
    if clock:
        x=x.clone();x[:,:,4]=(x[:,:,4]-6/76.).clamp_min(0.)
    for i in range(0,len(x),512):
        a=[t[i:i+512].cuda()for t in (x,p,g)]
        task=torch.full((len(a[0]),),j,dtype=torch.long,device="cuda")
        z=[net(*a,task)for net in nets]
        items.append(torch.stack([t[0]for t in z]).mean(0).cpu().numpy())
        b.append(torch.stack([t[1]for t in z]).mean(0).cpu().numpy())
        conf.append(torch.stack([t[3].sigmoid()for t in z]).mean(0).cpu().numpy())
    return np.concatenate(items),np.concatenate(b),np.concatenate(conf)
def evaluate(k,out,subset=POP):
    (x,p,g,y),event=block(k,subset)
    _,base,_=unpack(x,p,g);n=len(subset)
    truth=y.numpy();allmetrics=[]
    bins=np.repeat(np.ceil(event.reshape(-1)/50.).astype(int),2)
    time=np.arange(LENGTH[k])[None]
    # The forecaster receives no scoring clock: this window is defined only for the report.
    win=(time>=bins[:,None])&(time<bins[:,None]+5)
    axis=x[...,5:8].numpy()
    hidden=np.tile(np.repeat(np.arange(2),2),n*len(VARIANTS))[:,None]
    for label in NAMES:
        if label=="nominal":
            z=base.numpy();q=torch.cat([base[...,:16],x[...,14:26]],-1).numpy()
            prob=np.full(truth.shape[:2],.5)
        elif label=="ridge":
            with np.load(verify(DIR/"tlridge"/TASKS[k])/"weights.npz")as f:z,q=forecast(x,p,g,dict(f))
            prob=np.full(truth.shape[:2],.5)
        else:
            nets=model("coupled"if label=="clock_lag"else label,"cuda")
            z,q,prob=run(x,p,g,k,nets,label=="clock_lag")
        diff=z-truth;v=abs(diff)
        nxt=abs(q[:,:-1,15]-truth[:,1:,15]);force=v[:,:,15];net=np.linalg.norm(diff[...,12:15],axis=-1)
        angle=abs(q[:,:-1,16:22]-x[:,1:,14:20].numpy()).mean(2)
        def at(a):return (a*win).sum(1)/win.sum(1)
        fields=dict(force_N=force.mean(1),net_N=net.mean(1),speed_mrad_s=v[:,:,:6].mean((1,2))*1000.,
             torque_mNm=v[:,:,6:12].mean((1,2))*1000.,next_N=nxt.mean(1),next_q_mrad=angle.mean(1)*1000.,
             event_N=at(force),event_net_N=at(net),peak_err_N=force.max(1),
             brier=np.mean((prob-hidden)**2,axis=1))
        a=np.stack(list(fields.values()),-1).reshape(n,len(VARIANTS),4,len(fields)).mean(2)
        assert np.isfinite(a).all()
        allmetrics.append(a)
    if out:
        np.savez(out/"metric.npz",score=np.stack(allmetrics))
        result(dict(n=n,methods=NAMES,keys=list(fields),task=TASKS[k],peak_MB=torch.cuda.max_memory_allocated()/1.e6))
    return fields,np.stack(allmetrics)
def grade(out):
    summary=[];change=[]
    for task in TASKS:
        p=dep(task)
        with np.load(p/"metric.npz")as f:v=f["score"]
        keys=json.loads((p/"result.json").read_text())["keys"]
        for j,scenario in enumerate(VARIANTS):
            for h,name0 in enumerate(NAMES):
                q=v[h,:,j]
                summary.append(dict(task=task,setting=scenario,method=name0,n=len(q),**dict(zip(keys,q.mean(0)))))
                if name0=="coupled":continue
                d=q-v[NAMES.index("coupled"),:,j]
                g=np.random.default_rng(88601)
                draws=np.zeros((6000,len(keys)))
                for t in (0,128):
                    for l in range(0,len(draws),200):
                        draws[l:l+200]+=.5*d[t:t+128][g.integers(128,size=(200,128))].mean(1)
                lo,hi=np.quantile(draws,[.025,.975],0)
                for i,k in enumerate(keys):
                    change.append(dict(task=task,setting=scenario,reference=name0,metric=k,n=len(q),lower=int((d[:,i]>0).sum()),
                                 improvement=d[:,i].mean(),lo=lo[i],hi=hi[i]))
    export(out/"scores.csv",summary);export(out/"comparisons.csv",change)
    result(dict(n=len(POP),tasks=4,settings=VARIANTS,rows=len(summary)))
def plan():
    p={task:Task("mx_tograde.py",(j,),files=FILES,gpu=4400)for j,task in enumerate(TASKS)}
    p["summary"]=Task("mx_tograde.py",("summary",),tuple(p));return p
if __name__=="__main__":
    seed(88602)
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:evaluate(int(sys.argv[1]),out)
