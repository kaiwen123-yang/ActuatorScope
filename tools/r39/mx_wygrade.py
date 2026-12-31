"""Independent W futures grade both parts of waveform error after sealing the forecast.
All mechanism siblings and measurement histories remain nested within a parent."""
from mx_wypredict import (MODES,SPLITS,S,N,read,DIR,verify,Task,dep,result,Path,os,np,json,sys,export)
from mx_wyfit import GROUP
from wa_fields import actual,token,EPS,unit,length,safe
from wa_metrics import fields,comparison,splits
F=S+("mx_wypredict.py","mx_wygrade.py","wa_metrics.py","wa_fields.py",
      DIR/"wypredict/summary/done.json",*tuple(DIR/"wypredict"/m/"done.json"for m in MODES))
def av(t):return np.mean(t.reshape(len(t),-1),-1,dtype="d")
def measure(k,j):
    G=[];W=[];H=[]
    for i in range(j,j+N):
        a,b,c=zip(*(actual(k,i,t,True)for t in range(3)))
        G.append(np.concatenate(a,1));W.append(np.concatenate(b,1));H.append(np.concatenate(c,1))
    w=np.stack(W).transpose(0,1,2,4,5,3)
    f=fields(k,slice(j,j+N))
    with np.load(verify(DIR/"wykernel"/(k+str(j)))/"transport.npz")as a:K=a["K"]
    return np.stack(G),w,np.stack(H),f["L"],f["probe"].astype(float),K
def evaluate(z,W,G,obj):
    gt,T,X,L,P,K=obj;n=len(z);K=K.astype(float)
    err=z[:,:,None].astype(float)-X
    J=(W[:,:,None,:,:,12:].astype(float)-T[...,12:])*EPS
    # Compute physical transport in original units, before applying any per-channel unit conversions.
    def split(d):
        u=d[...,43:,:].reshape(n,2,6,234,-1)
        feed=K.reshape(n,2,1,1677,234)@u
        A=d[...,:43,:];f=feed.reshape(A.shape)
        return A,f,A-f
    data={};identity=0.
    for k,a in (("base",err[...,None]),("action",J)):
        A,R,C=split(a)
        for name,ix in (("force",slice(0,1)),("current",slice(3,9)),("shaft",slice(9,15)),
                          ("Ipeak",slice(31,37)),("Tpeak",slice(37,43))):
            q,b,c=[t[...,ix,:]*1000. for t in (A,R,C)]
            label=k+"_"+name
            data[label]=np.sqrt(av(q*q))
            data[label+"_wire"]=np.sqrt(av(b*b));data[label+"_residual"]=np.sqrt(av(c*c))
            data[label+"_cross"]=av(2.*b*c)
            data[label+"_interaction"]=np.sqrt(av((q[:,1]-q[:,0])**2))
            r=abs(av(q*q)-av(b*b)-av(c*c)-av(2.*b*c))
            identity=max(identity,float((r/(1.+av(q*q)+av(b*b)+av(c*c))).max()))
        data[k+"_command"]=np.sqrt(av(a[...,43:,:]**2))*(1.e3 if k=="base"else 1.e6)
    y=gt@L[:,:,None];p=(G.astype(float)@L)[:,:,None]
    angle=1.-(unit(p)*unit(y)).sum(-1)
    ratio=length(p-y)/np.maximum(1.e-8,length(y)+length(p))
    for k,h in (("force",slice(0,2)),("motor",slice(6,18)),("current",slice(6,12)),("shaft",slice(12,18))):
        data[k+"_direction"]=av(angle[...,h])
        data[k+"_distance"]=av(ratio[...,h])
    data["peak_distance"]=av(ratio[...,18:])
    V=P[:,:,None].swapaxes(-1,-2)
    hit=lambda a:safe(a)[...,6:,:]@V>.02
    a,b=hit(y),hit(p)
    data["projection"]=av(a!=b)
    data["joint_sign"]=av(a[...,:6].any(-2)!=b[...,:6].any(-2))
    assert identity<1.e-9 and all(np.isfinite(t).all()for t in data.values())
    return data,identity
def block(k,j,out):
    obs=measure(k,j)
    results={};errors=[]
    for name in MODES:
        p=verify(DIR/"wypredict"/name)
        with np.load(p/(k+".npz"))as a:
            vals,err=evaluate(*(a[v][j:j+N]for v in ("z","W","G")),obs)
        errors.append(err)
        for t,b in vals.items():results[name+"."+t]=b
    np.savez(out/"scores.npz",**results)
    result(dict(n=N,k=k,first=j,maxerr=max(errors)))
def report(out):
    values=[];errors=[];effects=[];energy=[]
    for k in SPLITS:
        a=[]
        for j in range(0,GROUP[k][1],N):
            v=dep(k+str(j));errors.append(json.loads((v/"result.json").read_text())["maxerr"])
            a.append(dict(np.load(v/"scores.npz")))
        data={m:{}for m in MODES}
        for key in a[0]:
            m,h=key.split(".")
            data[m][h]=np.concatenate([v[key]for v in a])
        sections=splits(k,GROUP[k][1])
        rows,pairs=comparison(data,sections,"joint",64812)
        values.extend(dict(split=k,**v)for v in rows)
        effects.extend(dict(split=k,**v)for v in pairs)
        for g,ix in sections.items():
            for m,d in data.items():
                for field in d:
                    if not field.endswith("_cross"):continue
                    h=field[:-6]
                    a,b,c=[np.mean(d[h+t][ix]**2)for t in ("","_wire","_residual")]
                    x=np.mean(d[field][ix]);assert abs(a-b-c-x)<1.e-8*(1.+a+b+c)
                    energy.append(dict(split=k,group=g,method=m,metric=h,n=len(ix),total=a,wire=b,residual=c,
                           interaction=x,ratio=a/(b+c+1.e-20)))
    for name,t in (("metrics",values),("contrast",effects),("power",energy)):export(out/(name+".csv"),t)
    result(dict(n=168,measurements=168*12,models=len(MODES),closure=max(errors)))
def plan():
    q={}
    for k in SPLITS:
        for j in range(0,GROUP[k][1],N):
            t=k+str(j)
            files=tuple(DIR/"wameasure"/token(k,i,u)/"done.json"for i in range(j,j+N)for u in range(3))
            q[t]=Task("mx_wygrade.py",(k,j),files=F+files+(DIR/"wykernel"/t/"done.json",DIR/"wabase"/k/"done.json"))
    q["summary"]=Task("mx_wygrade.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:block(sys.argv[1],int(sys.argv[2]),out)
