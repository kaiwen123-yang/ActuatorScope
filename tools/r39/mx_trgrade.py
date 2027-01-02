"""Separately measure true-state errors, force-balance residuals, and one-step prediction."""
from mx_trfit import (SOURCE,DIR,TOP,KINDS,model,model_paths,seed,torch,np,inputs,
                      Task,verify,dep,result,Path,os,sys,json,export)
from tr_model import equations,physics,test_projection,chunks,name
from tl_observer import TASKS,LENGTH,imbalance
from mx_tlgrade import ci
SPLITS=("cal","dev")
FIELDS=("x","prior","physics","y","inner")
WAVES=("original","shift")
F=SOURCE+("mx_trfit.py","mx_trgrade.py","mx_tlgrade.py",DIR/"trfit/summary/done.json",
        DIR/"trfit/normalize/done.json",*(p/"done.json"for k in KINDS for p in model_paths(k)))
def internal_only(name):
    return name.startswith(("hidden_","from_"))or name in ("accel_rad_s2","friction_mNm","memory","i_mA","damping","reference_mrad","elastic_resid_mNm","motor_resid_mNm")
def read(s,j,count=None):
    v={k:[]for k in FIELDS}
    for r,h in chunks(s)[:count]:
        with np.load(verify(DIR/"trdata"/name(r,h))/"internal.npz")as f:
            for k in FIELDS:v[k].append(f[k][:,j,:,:,:,:LENGTH[j]])
    return [torch.from_numpy(np.concatenate(q)).flatten(0,3)for q in v.values()]
@torch.no_grad()
def apply(nets,x,p,g,j,dev="cuda"):
    rows=[];err=[]
    for start in range(0,len(x),320):
        a,b,c=[v[start:start+320].to(dev)for v in (x,p,g)]
        key=torch.full((len(a),),j,dtype=torch.long,device=dev)
        q=[m(a,b,c,key)for m in nets]
        # The two identities are nonlinear in D and slip. Report both before and after averaging.
        def measures(z,latent):
            torque=z[...,6:12]
            e,v=equations(latent,z[...,:6],nets[0].parameters_si)
            return torch.stack((abs(e-torque),abs(v-torque)),-1)
        constraint=torch.stack([measures(v[0],v[4])for v in q])
        z,step,inner=[torch.stack([v[k]for v in q]).mean(0)for k in (0,1,4)]
        sign=torch.stack([v[3].sigmoid()for v in q]).mean(0)
        consistency=measures(z,inner)
        rows.append([v.cpu()for v in (z,step,inner,sign,consistency)])
        err.append(constraint.amax((0,1,2,3)).cpu())
    return [torch.cat([v[t]for v in rows])for t in range(5)],torch.stack(err).amax(0)
def causal(nets,d,j,dev):
    x,p,g=d
    q=apply(nets,x,p,g,j,dev)[0]
    x=x.clone();p=p.clone();g=g.clone()
    x[:,10:,32:44]+=1.;x[:,11:]=0.;p[:,11:]=0.;g[:,11:]=0.
    v=apply(nets,x,p,g,j,dev)[0]
    gap=max(float(abs(a[:,:n]-b[:,:n]).max()) for a,b,n in zip(q,v,[11,10,11,11,11]))
    assert gap<1.e-5,gap
    return gap
def metrics(truth,out):
    x,p,g,y,lat=truth
    z,step,inner,sign,eq=out
    n=len(y)//8;ht=y.shape[1]
    def grouped(a):return a.reshape(n,2,2,2,ht,*a.shape[2:])
    def mae(a):return a.reshape(n,2,-1).abs().mean(2).numpy().astype(float)
    actual=torch.cat((y[...,:16],x[...,14:26]),-1)
    w=grouped(z-y)
    future=step[:,:-1]-actual[:,1:]
    diff=grouped(inner-lat)
    delta=grouped(sign)-torch.arange(2)[None,None,:,None,None]
    prior=imbalance(g,z)
    t1,t2=equations(inner,z[...,:6],physics("cpu"))
    values=dict(speed_mrad=mae(w[...,:6])*1000.,shaft_mNm=mae(w[...,6:12])*1000.,
            net_N=mae(torch.linalg.vector_norm(w[...,12:15],dim=-1)),force_N=mae(w[...,15]),
            alpha_rad_s2=mae(w[...,16:]),next_N=mae(future[...,15]),next_mNm=mae(future[...,6:12])*1.e3,
            next_q_mrad=mae(future[...,16:22])*1.e3,
            t8_N=mae(w[:,:,:,:,8,15]),t8_mNm=mae(w[:,:,:,:,8,6:12])*1.e3,
            hidden_e_urad=mae(diff[...,:6])*1.e6,hidden_slip_mrad=mae(diff[...,6:12])*1.e3,
            accel_rad_s2=mae(diff[...,12:18]),friction_mNm=mae(diff[...,18:24])*1.e3,
            memory=mae(diff[...,24:30]),i_mA=mae(diff[...,30:36])*1.e3,damping=mae(diff[...,36:42]),
            reference_mrad=mae(diff[...,42:])*1000.,rigid_resid_mNm=mae(prior)*1.e3,
            elastic_resid_mNm=mae(eq[...,0])*1.e3,motor_resid_mNm=mae(eq[...,1])*1.e3,
            Brier=mae(delta.square()),from_elastic_mNm=mae(t1-y[...,6:12])*1000.,
            from_motor_mNm=mae(t2-y[...,6:12])*1000.)
    return values
def task(s,j,out):
    d=read(s,j);x,p,g=d[:3]
    rows=[];records=[];gap=0.
    for k in KINDS:
        nets=model(k,"cuda")
        gap=max(gap,causal(nets,(x[:32],p[:32],g[:32]),j,"cuda"))
        z,err=apply(nets,x,p,g,j)
        fields=metrics(d,z)
        if k in ("junction","exact","clean","uncross"):
            assert max(err.tolist())<2.e-5,(k,err)
        records.append(np.stack(list(fields.values()),-1))
        for l,mode in enumerate(WAVES):
            seen=k not in ("direct","coupled")
            row={key:(float(v[:,l].mean()) if seen or not internal_only(key) else "")for key,v in fields.items()}
            rows.append(dict(version=k,split=s,task=TASKS[j],setting=mode,n=len(x)//8,max_individual_s=float(err[0])if seen else "",
                        max_individual_m=float(err[1])if seen else "",**row))
        del nets
    data=np.stack(records)
    assert np.isfinite(data).all()
    np.savez(out/"score.npz",metrics=data)
    result(dict(n=len(x)//8,rows=rows,labels=list(fields),gap=gap))
def grade(out):
    rows=[];tests=[];raw=[];gaps=[]
    for s in SPLITS:
        for j,t in enumerate(TASKS):
            p=dep(job(s,j));b=json.loads((p/"result.json").read_text());rows.extend(b["rows"]);gaps.append(b["gap"])
            if s!="dev":continue
            with np.load(p/"score.npz")as f:M=f["metrics"]
            for h,setting in enumerate(WAVES):
                for i,k in enumerate(KINDS):
                    if k=="junction":continue
                    d=M[i,:,h]-M[KINDS.index("junction"),:,h]
                    a,c=ci(d,89461)
                    for m,metric in enumerate(b["labels"]):
                        if k in ("coupled","direct")and internal_only(metric):continue
                        tests.append(dict(task=t,setting=setting,reference=k,metric=metric,delta=d[:,m].mean(),
                           lower=int((d[:,m]>0.).sum()),lo=a[m],hi=c[m]))
                for l in range(len(M[0])):
                    v=dict(task=t,setting=setting,root=4910031+l//192,parent=l%192)
                    for k in ("coupled","junction","aux"):
                        for z in ("force_N","shaft_mNm","speed_mrad","net_N"):
                            v[k+"_"+z]=round(float(M[KINDS.index(k),l,h,b["labels"].index(z)]),8)
                    raw.append(v)
    export(out/"scores.csv",rows);export(out/"tests.csv",tests);export(out/"parents.csv",raw)
    result(dict(methods=KINDS,rows=len(rows),effects=len(tests),causal=max(gaps),algebra=test_projection()))
def job(s,j):return s+str(j)
def plan():
    q={job(s,j):Task("mx_trgrade.py",(s,j),files=F+inputs(s),gpu=5400)for s in SPLITS for j in range(len(TASKS))}
    q["summary"]=Task("mx_trgrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    seed(90500);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:task(sys.argv[1],int(sys.argv[2]),out)
