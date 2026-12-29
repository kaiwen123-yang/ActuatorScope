"""Measure realized and qualified effects separately for joint proposal diagnostics."""
from mx_descent import *
from mx_flow import digest

def analyze(legs,models,policies,plans,out):
    n=legs.shape[1]
    assert legs.shape==(2,n,16,1+len(models)*len(policies),30)
    lines=[];detail={};starts=[];vectors=[]
    for ti,task in enumerate(TASKS):
        ix=slice(4*ti,4*ti+4)
        for j,m in enumerate(models):
            for l,policy in enumerate(policies):
                k=1+j*len(policies)+l
                raw=legs[:,:,ix,k];ref=legs[:,:,ix,0]
                force=task in ("pad","pull")
                change=plans[m]["choice"][:,ix,l]>0
                gain=ref[...,int(force)]-raw[...,int(force)]
                inc=raw[...,6:]-ref[...,6:]
                diff=np.max(inc,axis=3)
                added=diff>EPS
                bigger=(inc>.05*ref[...,6:]+EPS).any(-1)
                pk=raw[...,3]-ref[...,3]
                ok=(~added)&(~(pk>EPS) if force else True)
                safe=ok.all(0)
                win=(gain>EPS)&ok
                cost=(raw[...,int(force)]-ref[...,int(force)])
                pred=plans[m]["estimated"][:,ix,l,0]
                forecast=plans[m]["base"][:,ix,0]-pred
                predicted_ok=plans[m]["ok"][:,ix,l]
                # Every unchanged option must match the baseline exactly.
                assert not np.any(gain[:,~change])
                if policy in ("guard","robust") and not predicted_ok.all():
                    assert np.max(plans[m]["estimated"][:,ix,l,1:]-plans[m]["base"][:,ix,1:])<=2.e-6
                winner=win.all(0)
                c=winner.sum();c0=win[0].sum();c1=win[1].sum()
                guarded=np.where(safe,gain[0],0.)
                lines.append(dict(task=task,model=m,policy=policy,n=n,legs=n*4,changed=int(change.sum()),
                  predicted_gain=forecast.mean(),base=ref[0,:,:,int(force)].mean(),improvement=gain[0].mean(),
                  worse=int((gain[0]<-EPS).sum()),extra=int(added[0].sum()),gt5=int(bigger[0].sum()),
                  peak_delta=pk[0].mean(),win=int(c0),fine_win=int(c1),both_win=int(c),
                  false_admit=int((predicted_ok&~ok[0]&change).sum()),unqualified=int((~safe).sum()),
                  screened_gain=guarded.mean(),peak_abs_error=np.max(abs(gain[1]-gain[0])),
                  worst=gain[0].min(),excess_dims=(inc[0]>EPS).sum(-1).mean()))
                for name,x in (("gain",gain[0]),("charge",added[0]),("valid",winner),("guarded",guarded),
                               ("change",change),("worst",diff[0])):
                    detail[f"{task}_{m}_{policy}_{name}"]=x
    export(out/"margin.csv",lines)
    save(out/"parents.npz",**detail)
    result(dict(roots=n,rows=len(lines),models=list(models),evaluated_legs=int(np.prod(legs.shape[:-1]))))

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    pack=lambda p:{k:v for k,v in np.load(p).items()}
    plans={k:pack(dep("m_"+k)/"plan.npz") for k in C_MODELS}
    legs=np.concatenate([pack(dep(f"s{i}")/"legs.npz")["score"]for i in range(0,ND,STEP)],axis=1)
    analyze(legs,C_MODELS,POLICIES,plans,out)
