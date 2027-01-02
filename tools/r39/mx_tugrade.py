"""Time-local identifiability, paired preparation effects, and separate accuracy of the shared state."""
from mx_tufit import (FILES,DIR,TOP,inputs,verify,dep,result,export,Task,Path,os,sys,json,KINDS,paths,norm,models,torch,np,seed)
from mx_trgrade import read,WAVES,TASKS,LENGTH,ci
from tu_belief import summary as moments
from mx_tulabel import population,DAMP
CUTS=(2,3,8,18,32)
SETTINGS=("cal","dev")
BLOCKS=(("load_g",0,1,210.),("kp_pp",1,7,18.),("damping_pp",7,13,30.),("kd_pp",13,19,13.),
        ("slew_pp",19,25,24.),("delay_ms",25,31,2.),("bandwidth_s_inv",31,37,53.),
        ("drag_mNm",37,43,DAMP*450.),("length_mrad",43,49,1.4),("speed_proxy",49,55,1.15),
        ("dead_urad",55,61,900.),("asym_pp",61,67,40.))
REFERENCES=("latent","plain","separate","point","uncross","direct","fused","nominal")
SRC=FILES+("mx_tufit.py","mx_trgrade.py","mx_tlgrade.py","mx_tugrade.py",
     TOP/"experiments/r39/tu_eval.md",DIR/"tufit/summary/done.json",
     *(p/"done.json" for k in KINDS for p in paths(k)))
def targets(s,n):
    with np.load(verify(DIR/"tulabel/summary")/(s+".npz"))as f:
        assert np.array_equal(f["parents"],np.array(population(s)))
        return torch.from_numpy(f["z"][:n])
@torch.no_grad()
def estimate(nets,x,p,g,j,device="cuda",batch=192):
    out=[];gap=0.
    for l in range(0,len(x),batch):
        v=[t[l:l+batch].to(device)for t in (x,p,g)]
        key=torch.full((len(v[0]),),j,dtype=torch.long,device=device)
        def apply(a,b,c):
            pred=[m(a,b,c,key)for m in nets]
            loc,sd=moments(pred)
            value=torch.stack([f[0]for f in pred]).mean(0)
            return loc,sd,value
        L,S,Y=apply(*v)
        if not l:
            a,b,c=[t.clone()for t in v]
            a[:,12:,32:44]+=2.;a[:,13:]=0.;b[:,13:]=0.;c[:,13:]=0.
            gap=max(float(abs(h[:,:13]-u[:,:13]).max()) for h,u in zip((L,S,Y),apply(a,b,c)))
            assert gap<1.e-6,gap
        out.append((L[:,CUTS].cpu(),S[:,CUTS].cpu(),Y.cpu()))
    return tuple(torch.cat(a)for a in zip(*out)),gap
def describe(values,target,y,j,plain=False,nominal=False):
    # Flattened order in trdata is parent, motion, gain sign, preparation, time, coordinate.
    n=len(target)
    def group(x):return x.reshape(n,2,2,2,*x.shape[1:])
    z,scale,value=values
    theta=target[:,None,:,None,None,:]
    z=group(z);S=group(scale)
    # At index 2 the effective gain has changed internally, but the just-received packet cannot reveal it.
    zero=float((z[:,:,:,0:1,0]-z[:,:,0:1,0:1,0]).abs().max())
    assert zero<1.e-5,zero
    error=(z-theta).abs()
    stats={}
    for k,l,r,factor in BLOCKS:
        if not j or k!="load_g":
            a=error[...,l:r]*torch.as_tensor(factor)
            stats[k]=a.mean((2,3,5)).numpy().astype(float)
    adj=error[...,1:7]
    # Nominal no-information estimator z=0 uses no privileged prior.
    stats["kp_no_pulse"]=18.*adj[:,:,:,0].mean((2,4)).numpy().astype(float)
    stats["kp_pulse"]=18.*adj[:,:,:,1].mean((2,4)).numpy().astype(float)
    stats["kp_benefit"]=stats["kp_no_pulse"]-stats["kp_pulse"]
    stats["kp_sd"]=18.*S[...,1:7].mean((2,3,5)).numpy().astype(float)
    for h in (1,2):
        stats["cover"+str(h)]=(adj<=h*S[...,1:7]).float().mean((2,3,5)).numpy().astype(float)
    floor=9.*(target[:,1,1:7]-target[:,0,1:7]).abs().mean(-1).numpy()
    assert np.min(stats["kp_pp"][:,:,0]-floor[:,None])>-1.e-4
    assert np.max(abs(stats["kp_benefit"][:,:,:2]))<1.e-4
    state=group(value[:,CUTS]-y[:,CUTS])
    for k,l,r,f in (("speed_mrad",0,6,1000.),("shaft_mNm",6,12,1000.),("force_N",15,16,1.)):
        stats[k]=f*state[...,l:r].abs().mean((2,3,5)).numpy().astype(float)
    return stats,floor,zero
def compute(s,j,limit=None,netset=None,device="cuda"):
    x,p,g,y,u=read(s,j,limit)
    n=len(x)//8;target=targets(s,n)
    assert len(x)==8*n
    peak=0.;first=0.;allr=[];rows=[]
    labels=tuple(netset)if netset is not None else KINDS
    for k in (*labels,"nominal"):
        if k=="nominal":
            loc=torch.zeros((len(x),len(CUTS),67))
            v=loc,torch.zeros_like(loc),torch.zeros_like(y)
        else:
            nets=netset[k] if netset is not None else models(k,device)
            v,gap=estimate(nets,x,p,g,j,device)
            peak=max(peak,gap)
        d,bound,z=describe(v,target,y,j)
        first=max(first,z)
        allr.append(np.stack(list(d.values()),-1))
        for w,h in enumerate(WAVES):
            for t,index in enumerate(CUTS):
                def entry(m):
                    if k in ("nominal","plain")and m in ("speed_mrad","shaft_mNm","force_N"):return ""
                    if k in ("nominal","point")and m in ("kp_sd","cover1","cover2"):return ""
                    return d[m][:,w,t].mean()
                rows.append(dict(version=k,split=s,task=TASKS[j],setting=h,n=n,cut=index,
                          indistinguishable_pp=float(bound.mean())if t==0 else "",
                          **{field:entry(field)for field in d}))
    return np.stack(allr),dict(rows=rows,first=first,causal=peak,n=n,keys=list(d))
def grade(out):
    rows=[];tests=[];prep=[];checks=[]
    fields=["kp_pp","shaft_mNm","speed_mrad","force_N","delay_ms","dead_urad"]
    for s in SETTINGS:
        for j,name in enumerate(TASKS):
            p=dep(s+str(j));info=json.loads((p/"result.json").read_text());rows.extend(info.pop("rows"))
            keys=info["keys"];checks.append(info)
            if s!="dev":continue
            with np.load(p/"parents.npz")as f:a=f["d"]
            names=(*KINDS,"nominal")
            assert a.shape==(len(names),384,2,len(CUTS),len(keys))
            for w,h in enumerate(WAVES):
                for t,c in enumerate(CUTS):
                    v=a[:,:,w,t]
                    for k in REFERENCES:
                        cols=[m for m in fields if k not in ("nominal","plain")or m not in ("shaft_mNm","speed_mrad","force_N")]
                        d=(v[names.index(k)]-v[0])[:,[keys.index(m) for m in cols]]
                        # Resample physical parents once for the full vector of outcomes below.
                        for u,m in enumerate(cols):
                            tests.append((dict(task=name,setting=h,cut=c,reference=k,metric=m),d[:,u]))
                    for idx,k in enumerate(KINDS):
                        prep.append((dict(task=name,setting=h,cut=c,version=k),v[idx,:,keys.index("kp_benefit")]))
    def emit(records):
        values=np.column_stack([q for _,q in records])
        rng=np.random.default_rng(821315);n=4096
        w=np.zeros((n,384),np.float64)
        for start in (0,192):
            w[:,start:start+192]=rng.multinomial(192,np.full(192,1/192.),size=n)
        low,high=np.quantile((w/384.)@values,[.025,.975],axis=0)
        return [dict(**row,better=int((q>0.).sum()),worse=int((q<0.).sum()),delta=q.mean(),lo=low[j],hi=high[j])for j,(row,q)in enumerate(records)]
    export(out/"metrics.csv",rows);export(out/"gaps.csv",emit(tests));export(out/"preparation.csv",emit(prep))
    result(dict(rows=len(rows),comparisons=len(tests),preparations=len(prep),first=max(v["first"] for v in checks),
        causal=max(v["causal"]for v in checks)))
def plan():
    q={s+str(j):Task("mx_tugrade.py",(s,j),files=SRC+inputs(s),gpu=6200) for s in SETTINGS for j in range(4)}
    q["summary"]=Task("mx_tugrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    seed(90271);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        a,c=compute(sys.argv[1],int(sys.argv[2]))
        assert np.isfinite(a).all()
        np.savez(out/"parents.npz",d=a);result(c)
