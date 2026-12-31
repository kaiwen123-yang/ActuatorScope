"""Orthogonal decomposition on physical paired-response labels. No controller training or choice."""
from wa_fields import DATA,GROUP,BLOCKS,EPS,DIR,token,actual,parts,IDX,np
from mx_flow import result,Task,dep
from qx_stats import export
import os,sys,json,csv
from pathlib import Path
FILES=DATA+("wa_fields.py","zt_input.py","zw_data.py","qx_stats.py")
def anova(X):
    # First two axes are law and paired noise draw. Remaining axes are in one unit.
    x=X.astype(float).reshape(2,X.shape[1],-1)
    av=x.mean((0,1),keepdims=True)
    mech=x.mean(1,keepdims=True)-av
    noise=x.mean(0,keepdims=True)-av
    mixed=x-av-mech-noise
    square=lambda t:float(np.mean(t*t))
    a,b,c,d=map(square,(av,mech,noise,mixed))
    unpaired=2.*(c+d);paired=4.*d
    # The cross-law difference at fixed noise has population variance 4 times the interaction.
    gap=np.var(x[1]-x[0],axis=0).mean()
    test=max(abs(square(x)-a-b-c-d),abs(gap-paired),abs(np.var(x,axis=1).sum(0).mean()-unpaired))
    assert test<max(1.e-20,square(x)*1.e-10)
    return dict(all_sq=square(x),mean_sq=a,law_sq=b,noise_sq=c,mixed_sq=d,
                independent_sq=unpaired,paired_sq=paired,error=test)
def one(k,i,upto=None):
    tuples=[actual(k,i,a,True)for a in range(BLOCKS[k]if upto is None else upto)]
    score,wave,hold=[np.concatenate(v,axis=1)for v in zip(*tuples)]
    w=wave.astype(float)*EPS
    g=score*EPS
    proof=[]
    for label,z in (("dF_N",w[...,0]),("dI_A",w[...,3:9]),("dT_Nm",w[...,9:15]),("dU_rad",w[...,43:49]),
          ("level_F_N",hold[...,0]),("level_I_A",hold[...,3:9]),("level_T_Nm",hold[...,9:15]),("level_U_rad",hold[...,43:49]),
          ("force_N",g[...,0,:]),("slide_N",g[...,1,:]),("xy_mm",g[...,2:4,:]),
          ("I_A",g[...,6:12,:]),("T_Nm",g[...,12:18,:]),("peak_I_A",g[...,18:24,:]),("peak_T_Nm",g[...,24:,:])):
        proof.append(dict(index=i,kind=label,**anova(z)))
    return proof
def run(k,out):
    rows=[]
    for i in range(GROUP[k][1]):rows.extend(one(k,i))
    export(out/"measures.csv",rows);result(dict(k=k,n=GROUP[k][1],rows=len(rows)))
def report(out):
    data=[];overall=[];stats=[]
    rng=np.random.default_rng(62735)
    for k,(r,n)in GROUP.items():
        with open(dep(k)/"measures.csv")as f:rows=list(csv.DictReader(f))
        assert len(rows)==15*n
        for group,indices in (("all",list(range(n))),("known",[i for i in range(n)if i%4<2]),("new",[i for i in range(n)if i%4>=2])):
            if k!="dev"and group!="all":continue
            arr=np.array(indices);m=len(arr)
            W=rng.multinomial(m,np.full(m,1./m),size=16000)/m
            for label in sorted({v["kind"]for v in rows}):
                rt=[v for v in rows if v["kind"]==label]
                assert [int(v["index"])for v in rt]==list(range(n))
                a={t:np.array([float(v[t])for v in rt])[arr]for t in rt[0]if t not in ("index","kind")}
                mean={t:z.mean()for t,z in a.items()};total=mean["all_sq"]
                assert total>0. and mean["independent_sq"]>0.
                f=dict(split=k,group=group,kind=label,n=m,repeats=2*BLOCKS[k])
                correct=2*BLOCKS[k]/(2*BLOCKS[k]-1)
                u=mean["paired_sq"]/mean["independent_sq"]
                q=W@a["paired_sq"]/np.maximum(1.e-23,W@a["independent_sq"])
                lo,hi=np.quantile(q,[.025,.975])
                stats.append(dict(**f,ratio=u,low=lo,high=hi,
                      smaller=int((a["paired_sq"]<a["independent_sq"]).sum()),
                      independent=np.sqrt(mean["independent_sq"]*correct),paired=np.sqrt(mean["paired_sq"]*correct)))
                data.append(dict(**f,rms=np.sqrt(total),mean_frac=mean["mean_sq"]/total,law_frac=mean["law_sq"]/total,
                    noise_frac=mean["noise_sq"]/total,interaction_frac=mean["mixed_sq"]/total,
                    empiric_floor=np.sqrt(mean["noise_sq"]+mean["mixed_sq"]),maxerr=a["error"].max()))
    export(out/"decomposition.csv",data);export(out/"paired.csv",stats)
    result(dict(n=sum(a[1]for a in GROUP.values()),rows=len(data),gap=max(v["maxerr"]for v in data),
                closure=max(abs(sum(v[f+"_frac"]for f in ("mean","law","noise","interaction"))-1.)for v in data)))
def plan():
    q={k:Task("mx_wanoise.py",(k,),files=FILES+parts(k))for k in GROUP}
    q["summary"]=Task("mx_wanoise.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:run(sys.argv[1],out)
