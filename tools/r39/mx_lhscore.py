"""Seal scores before reading labels. All channel statistics are clustered by physical parent."""
from mx_lhpolicy import *
from kv_predict import infer_r
from mx_kvpeak import read_peak
from dx_contactctl import joint_contact
from lh_space import MENU
from base39 import export
XFILES=PFILES+("mx_lhpolicy.py",DIR/"lhpolicy/summary/done.json",DIR/"lhfit/summary/done.json")
NAMES=("physics","kv_late")+tuple(p+k for p in ("random_","policy_")for k in VERSIONS)
def predict(d,name):
    if name=="physics":
        q=d["trajectory"][...,:43]
        y=summary_of(torch.as_tensor(q),torch.as_tensor(d["peak"]),torch.as_tensor(d["rms"])).numpy()
        return q[None],(y-y[...,:1,:])[None]
    rows=[]
    for i,s in enumerate(SEEDS):
        if name=="kv_late":
            c=d["c"];raw=dict(trace=d["trajectory"].astype("f"),a=c[...,:66].astype("f"),
                    h=c[...,66:178].astype("f"),g=c[...,178:].argmax(-1))
            z=infer_r(raw,*read_peak("late_time",43201+i))
            v=summary_of(torch.as_tensor(z.astype(float)),torch.as_tensor(d["peak"]),torch.as_tensor(d["rms"])).numpy()
            g=v-v[...,:1,:]
        else:
            tag,key=name.split("_")
            net,spec=load_model("lhfit"if tag=="random"else"lhpolicy",key,s)
            z,g=score_model(d,net,spec)
        assert np.max(abs(g[...,0,:]))<EPS
        rows.append((z,g))
    return tuple(np.stack(q)for q in zip(*rows))
def seal_forecast(name,out):
    setup(44100)
    for k,fn,part in (("random",kv,"check"),("cal",pool,"cal"),("proposals",pool,"check")):
        d=fn(part);q,g=predict(d,name)
        assert np.isfinite(q).all()and np.isfinite(g).all()
        save(out/(k+".npz"),diff=g,trace=q[...,5:,:15].astype("f"))
    result(dict(method=name))
def read_labels(k):
    if k=="random":return kv("check",True)
    return pool("cal"if k=="cal"else"check",True)
def counts(y,p,axis):
    up=y>EPS;down=y<-EPS;correct=(up&(p>EPS))|(down&(p<-EPS))
    return dict(nonzero=int((up|down).sum()),correct=int(correct.sum()),increases=int(up.sum()),
            missed=int((up&(p<=EPS)).sum()),false_alarm=int((~up&(p>EPS)).sum()),
            mae=float(abs(y-p).mean()),wrong_weight=float((abs(y)*~correct).mean()))
def grade(out):
    rows=[];seeds=[];axes=[];pairs=[];tests=[];conditions=[]
    for part in ("random","cal","proposals"):
        z,y=read_labels(part);truth=delta(y)
        values={}
        for name in NAMES:
            data=np.load(dep(name)/(part+".npz"))
            p=data["diff"][...,1:,:].astype(float)
            e=data["trace"].astype(float)-z[None,...,5:,:15]
            n=p.shape[1];v={}
            # Mean trajectory error before comparison, no pseudoreplication of channel counts.
            for k,sl in (("force_N",slice(0,1)),("current_A",slice(3,9)),("shaft_Nm",slice(9,15))):
                v[k]=np.sqrt((e[...,sl]**2).mean((-1,-2))).mean((2,3))
            for field,sl in CELLS.items():
                a=truth[None,...,sl];b=p[...,sl]
                mask=(abs(a)>EPS)
                wrong=mask&((abs(b)<=EPS)|(a*b<=0))
                mean=lambda x:x.reshape(len(p),n,-1).mean(-1)
                v[field+"_mae"]=mean(abs(b-a));v[field+"_wrong_mass"]=mean(abs(a)*wrong)
                v[field+"_miss_count"]=mean((a>EPS)&(b<=EPS))
                v[field+"_false_count"]=mean((a<=EPS)&(b>EPS))
                for i,estimate in enumerate(b):
                    c=counts(a[0],estimate,sl)
                    seeds.append(dict(split=part,method=name,channel=field,seed=i,n=n,**c))
                    if field in ("rms_A","rms_Nm","peak_A","peak_Nm")and part=="proposals":
                        for j in range(6):axes.append(dict(method=name,channel=field,seed=i,axis=j+1,**counts(a[0,...,j],estimate[...,j],sl)))
            for tag,idx in (("all",np.arange(n)),("unseen",np.arange(n)[np.arange(n)%4>=2])):
                if part=="cal"and tag=="unseen":continue
                a=truth[None,idx,...,4:28];b=p[:,idx,...,4:28]
                correct=((a>EPS)&(b>EPS))|((a<-EPS)&(b<-EPS))
                up=(a>EPS)
                nonzero=(abs(a)>EPS)
                den=nonzero.sum((2,3,4)).clip(1);dpos=up.sum((2,3,4)).clip(1)
                names={"accuracy":correct.sum((2,3,4))/den,"miss_rate":(up&(b<=EPS)).sum((2,3,4))/dpos,
                       "false_rate":((~up)&(b>EPS)).sum((2,3,4))/(~up).sum((2,3,4)).clip(1)}
                items={**{k:d[:,idx]for k,d in v.items()},**names}
                rows.append(dict(split=part,group=tag,method=name,n=len(idx),**{k:t.mean()for k,t in items.items()}))
                values[(name,tag)]={k:t.mean(0)for k,t in items.items()}
        for tag in ("all","unseen"):
            if part=="cal"and tag=="unseen":continue
            for method,ref in (("policy_signed","physics"),("policy_signed","kv_late"),("policy_signed","policy_independent"),
                    ("policy_signed","policy_split"),("policy_signed","random_signed"),("random_signed","random_independent"),
                    ("policy_split","policy_twin")):
                for key in ("accuracy","miss_rate","false_rate","rms_A_mae","rms_Nm_mae","peak_A_mae","peak_Nm_mae","force_N"):
                    tests.append((dict(split=part,group=tag,method=method,reference=ref,metric=key),
                             values[method,tag][key]-values[ref,tag][key]))
    for row,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**row,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h,lower=int((d<0).sum())))
    for k,values in (("means",rows),("counts",seeds),("axes",axes),("pairs",pairs)):export(out/(k+".csv"),values)
    result(dict(n=72,tests=len(pairs),methods=NAMES,eps=EPS,fields=list(CELLS)))
def plan():
    for g in ("lhfit","lhpolicy","lhpool"):verify_graph(g,True)
    jobs={k:Task("mx_lhscore.py",(k,),files=XFILES)for k in NAMES}
    jobs["summary"]=Task("mx_lhscore.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade(out)
    else:seal_forecast(k,out)
