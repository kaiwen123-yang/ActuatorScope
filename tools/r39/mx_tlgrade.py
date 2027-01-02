"""Compare calibrated linear histories, physical signals and one common observation model on four tasks."""
from mx_tlfit import (F,DIR,Task,verify,dep,result,groups,name,seed,model,receipt,VERSIONS,torch,np,
                      os,sys,Path,json,export,TOP)
from tl_observer import TASKS,LENGTH,unpack,imbalance
from tl_plant import CUT,STRIDE
from mx_tlridge import forecast
METHODS=("nominal","ridge",*VERSIONS)
SPLITS=("cal","dev")
SOURCE=F+("mx_tlfit.py","mx_tlridge.py","mx_tlgrade.py",DIR/"tlfit/normalize/done.json",DIR/"tlfit/summary/done.json",
         *(a for k in VERSIONS for a in receipt(k)),*(DIR/"tlridge"/t/"done.json"for t in TASKS))
def block(split,j):
    v={k:[]for k in ("x","prior","physics","y")}
    for r,start in groups(split):
        with np.load(verify(DIR/"tlroll"/name(r,start))/"data.npz")as f:
            for k in v:v[k].append(f[k][:,j,:,:,:LENGTH[j]])
    return [torch.from_numpy(np.concatenate(a)).flatten(0,2) for a in v.values()]
@torch.no_grad()
def predict(net,x,p,g,j,n=96):
    z=[];q=[];prob=[]
    for i in range(0,len(x),n):
        a,b,c=[t[i:i+n]for t in (x,p,g)]
        k=torch.full((len(a),),j,dtype=torch.long)
        values=[m(a,b,c,k)for m in net]
        z.append(torch.stack([v[0]for v in values]).mean(0))
        q.append(torch.stack([v[1]for v in values]).mean(0))
        prob.append(torch.stack([v[3].sigmoid()for v in values]).mean(0))
    return [torch.cat(y).numpy()for y in (z,q,prob)]
def test(net,x,p,g,j):
    a,b,c=predict(net,x,p,g,j)
    t=CUT[j]
    u=x.clone();u[:,t:,32:44]+=1.0;u[:,t+1:]=0.
    z,q,r=predict(net,u,p,g,j)
    gap=max(abs(z[:,:t+1]-a[:,:t+1]).max(),abs(q[:,:t]-b[:,:t]).max(),abs(r[:,:t+1]-c[:,:t+1]).max())
    # Exact comparison in the paired input before the internal change has caused an observable effect.
    arm=a.reshape(-1,2,3,*a.shape[1:])
    same=abs(arm[:,0,:,:3]-arm[:,1,:,:3]).max()
    pulse=abs(arm[:,:,:,0:4]-arm[:,:,:1,0:4]).max()
    assert max(gap,same,pulse)<5.e-5,(gap,same,pulse)
    return float(max(gap,same,pulse))
def observations(x,p,g,y,j,v):
    _,base,_=unpack(x,p,g)
    state=base.numpy();naive=torch.cat((base[...,:16],x[...,14:26]),-1).numpy()
    with np.load(verify(DIR/"tlridge"/TASKS[j])/"weights.npz")as f:lin,nxt=forecast(x,p,g,dict(f))
    for k in METHODS:
        if k in ("nominal","ridge"):
            a,b=(state,naive)if k=="nominal"else(lin,nxt)
            yield k,a,b,np.full(a.shape[:2],.5),0.
        else:
            h=model(k)
            gap=test(h,x[:24],p[:24],g[:24],j)
            a,b,c=predict(h,x,p,g,j)
            yield k,a,b,c,gap
def measures(a,f,c,g,y,u,sl):
    n=len(a)//6
    # Rows are always [apparatus, mechanism, preparation, time, field].
    S=lambda z:z.reshape(n,2,3,*z.shape[1:])
    mean=lambda z:z.reshape(n,-1).mean(1)
    w=S(a-y)[:,:,:,sl]
    de=w[:,1]-w[:,0]
    interaction=de[:,1:]-de[:,:1]
    acts=w[:,:,1:]-w[:,:,:1]
    m=abs(w);idx=np.arange(y.shape[1])[sl];idx=idx[idx+1<y.shape[1]]
    b=S(abs(f[:,idx]-u[:,idx+1]))
    residual=S(imbalance(g,torch.as_tensor(a)).numpy())[:,:,:,sl]
    r=S(c)[:,:,:,sl];true=np.arange(2)[None,:,None,None]
    return dict(speed_mrad_s=mean(m[...,:6])*1.e3,shaft_mNm=mean(m[...,6:12])*1.e3,force_N=mean(m[...,15]),
             net_N=mean(np.linalg.norm(m[...,12:15],axis=-1)),acc_rad_s2=mean(m[...,16:]),
             pressure_component_N=mean(abs(w[...,15]-w[...,14])),balance_mNm=np.sqrt(mean(residual**2))*1000.,
             gain_contrast_N=mean(abs(de[...,15])),action_contrast_N=mean(abs(acts[...,15])),
             interaction_N=mean(abs(interaction[...,15])),next_N=mean(b[...,15]),next_speed_mrad_s=mean(b[...,:6])*1000.,
             next_shaft_mNm=mean(b[...,6:12])*1000.,next_q_mrad=mean(b[...,16:22])*1000.,next_i_mA=mean(b[...,22:28])*1000.,
             brier=mean((r-true)**2),correct=mean((r>=.5)==true))
def task(split,j,out):
    x,p,g,y=block(split,j);np.testing.assert_array_equal(x.numpy().reshape(-1,2,3,LENGTH[j],98)[:,0,:,:3],
              x.numpy().reshape(-1,2,3,LENGTH[j],98)[:,1,:,:3])
    u=torch.cat((y[...,:16],x[...,14:26]),-1).numpy()
    gaps=[];w=[];scores=[];probes=[]
    for k,a,b,c,gap in observations(x,p,g,y,j,u):
        gaps.append(gap);assert np.isfinite(a).all() and np.isfinite(b).all()
        for whom,sl in (("full",slice(None)),("choose",slice(8,9)),("late",slice(CUT[j],CUT[j]+1)),("end",slice(-8,None))):
            v=measures(a,b,c,g,y.numpy(),u,sl)
            scores.append(dict(split=split,method=k,task=TASKS[j],phase=whom,n=len(a)//6,**{k0:float(q.mean())for k0,q in v.items()}))
            w.append(np.stack(list(v.values()),-1))
        if k not in ("nominal","ridge"):
            r=c.reshape(-1,2,3,LENGTH[j]);n=len(r);t=np.arange(2)[None,:]
            for z in (2,4,6,8,10,14,CUT[j],LENGTH[j]-1):
                for h in range(3):
                    pred=r[:,:,h,z]
                    probes.append(dict(split=split,method=k,task=TASKS[j],n=n,packet=z,probe=h,
                          correct=float(((pred>=.5)==t).mean()),brier=float(((pred-t)**2).mean()),
                          confidence=float(np.maximum(pred,1.-pred).mean())))
    value=np.stack(w).reshape(len(METHODS),4,len(a)//6,-1)
    assert np.isfinite(value).all()
    np.savez(out/"per_parent.npz",value=value)
    result(dict(split=split,task=TASKS[j],n=len(a)//6,scores=scores,probes=probes,gap=max(gaps),metrics=list(v)))
def ci(d,seed):
    g=np.random.default_rng(seed);z=np.zeros((6000,d.shape[1]))
    assert len(d)==384
    for j in range(0,len(z),100):
        for i in (0,192):
            z[j:j+100]+=.5*d[i:i+192][g.integers(192,size=(100,192))].mean(1)
    return np.quantile(z,[.025,.975],axis=0)
def job(s,j):return s+str(j)
def grade(out):
    rows=[];arms=[];diff=[];pre=[];gaps=[]
    for s in SPLITS:
        for j,t in enumerate(TASKS):
            p=dep(job(s,j));q=json.loads((p/"result.json").read_text())
            gaps.append(q["gap"]);rows.extend(q["scores"]);arms.extend(q["probes"])
            if s!="dev":continue
            with np.load(p/"per_parent.npz")as f:v=f["value"]
            for parent in range(384):
                for k in ("coupled","ridge","direct","residual","undirected","exact","nogain"):
                    x=v[METHODS.index(k),0,parent]
                    pre.append(dict(task=t,method=k,root=4860031+parent//192,parent=parent%192,
                      **dict(zip(q["metrics"][:4],x[:4]))))
            for k in ("residual","undirected","exact","direct","projection","nogain","memoryless","nominal","ridge"):
                for m,phase in enumerate(("full","choose","late","end")):
                    data=v[METHODS.index(k),m]-v[METHODS.index("coupled"),m]
                    lo,hi=ci(data,86835)
                    for h,key in enumerate(q["metrics"]):
                        if key=='pressure_component_N' and t!='pad':continue
                        diff.append(dict(task=t,method="coupled",reference=k,phase=phase,n=len(data),metric=key,
                           gain=data[:,h].mean(),positive=int((data[:,h]>0).sum()),lo=lo[h],hi=hi[h]))
    for k,y in (("means",rows),("tests",diff),("confidence",arms),("parent",pre)):export(out/(k+".csv"),y)
    result(dict(split=SPLITS,methods=METHODS,n=384,maximum_gap=max(gaps),scores=len(rows),pairs=len(diff)))
def plan():
    d={job(s,j):Task("mx_tlgrade.py",(s,j),files=SOURCE+tuple(DIR/"tlroll"/name(r,t)/"done.json"for r,t in groups(s)))
       for s in SPLITS for j in range(4)}
    d["summary"]=Task("mx_tlgrade.py",("summary",),tuple(d));return d
if __name__=="__main__":
    seed(86815)
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:task(sys.argv[1],int(sys.argv[2]),out)
