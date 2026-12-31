"""Cross predicted neutral wire and transmitted response. Scores come from paired independent noise suffixes.
All averages conditioned on a parent are computed before any paired bootstrap."""
from mx_wtbasis import TYPES,SOURCES,Task,DIR,GROUP,N,jobs,dep,verify,np,sys,os,json,result,Path,packseq,export
from wa_metrics import fields,splits,comparison
from wa_fields import token,BLOCKS,actual,unit,safe,length,RMS,PK,EPS
S=SOURCES+("mx_wtgrade.py","wa_fields.py","wa_metrics.py")
JAC=("priorJ","neuralJ","gruJ")
def frame(k,j):
    x=verify(DIR/"wtbasis"/(k+str(j)))
    with np.load(x/"anchors.npz")as z:
        v=dict(z)
    obs=fields(k,slice(j,j+N))
    G=[];W=[];H=[]
    for t in range(j,j+N):
        a,b,c=zip(*(actual(k,t,h,True)for h in range(BLOCKS[k])))
        G.append(np.concatenate(a,1));W.append(np.concatenate(b,1));H.append(np.concatenate(c,1))
    J=np.stack(W)[...,43:49].reshape(N,2,-1,60,234).swapaxes(-1,-2).astype(float)
    return v,obs["L"],obs["probe"].astype(float),np.stack(G),J,np.stack(H)[...,43:49]
def stats(v,L,Q,G,J,H):
    n=len(G)
    av=lambda x:x.reshape(n,-1).mean(1)
    y=G@L[:,:,None];u=unit(y)
    scale=lambda a:np.sqrt(av(a**2))
    measured=J[...,12:];trueH=H
    V=Q[:,:,None].swapaxes(-1,-2)
    yproj=safe(y)@V
    b=(yproj[...,6:,:6].max(-2)>.02)
    z={}
    for i,a in enumerate(TYPES):
        D=v["D"][:,:,i,None]
        table={name:(D@v["du"][:,:,h,None],v["du"][:,:,h,None])for h,name in enumerate(JAC)}
        table.update(reclosed=(v["G"][:,:,i,None],v["native"][:,:,i,None]),oracleJ=(D@J,J))
        for name,(gp,jp)in table.items():
            local=gp@L[:,:,None]
            p=unit(local)
            cos=(p*u).sum(-1)
            # Higher alignment = lower direction error. Include zero directions without renormalizing the denominator.
            e=1.-cos
            err=length(safe(local)-safe(y))
            cp=safe(local)@V
            brier=np.not_equal(cp[...,6:,:6].max(-2)>.02,b)
            def axis(ix):
                return av((cp[...,ix,:]>.02)!=(yproj[...,ix,:]>.02))
            amp=av(abs(length(local[...,6:18,:])-length(y[...,6:18,:]))/(1.e-6+length(y[...,6:18,:])))
            z[a+"_"+name]=dict(wire_mrad=1000.*scale(v["U"][:,:,i,None]-trueH),
                 transmitted_urad=1.e6*EPS*scale(jp[...,12:]-measured),angle_all=av(e[...,RMS]),
                 motor=av(e[...,6:18]),current=av(e[...,6:12]),fifth=av(e[...,10]),shaft=av(e[...,12:18]),
                 force=av(e[...,:2]),position=av(e[...,2:4]),motor_rms=av(err[...,6:18]),peak=av(err[...,PK]),
                 projection=axis(slice(6,18)),crest=axis(slice(18,30)),joint=av(brier),amplitude=amp)
    return z
def grade(k,out,stop=None):
    values=[];counts=[];e=[]
    for j in range(0,GROUP[k][1] if stop is None else stop,N):
        v,L,Q,G,J,H=frame(k,j)
        assert G.shape==(N,2,2*BLOCKS[k],30,60)
        q=stats(v,L,Q,G,J,H);counts.append(v["contacts"]);e.append(v["chain"])
        assert all(np.isfinite(v).all()for row in q.values()for v in row.values())
        values.append(q)
    z={a:{b:np.concatenate([x[a][b]for x in values])for b in values[0][a]}for a in values[0]}
    c=np.concatenate(counts)
    # All net errors are reported as candidate - earlier model. Negative is better.
    n=len(c);g=splits(k,n)
    means,pairs=comparison(z,g,"original_reclosed",64731)
    for a in pairs:
        a["method"],a["reference"]=a["reference"],a["method"]
        a["delta"],a["low"],a["high"]=-a["delta"],-a["high"],-a["low"]
        a["improved"],a["lost"]=a["lost"],a["improved"]
    keep=[dict(split=k,**a)for a in means]
    if stop is not None:return keep[:1]
    rows=[dict(split=k,group=key,n=len(sel),method=name,contacts=c[sel,:,j].sum(),
               affected=(c[sel,:,j]>0).sum())for key,sel in g.items()for j,name in enumerate(TYPES)]
    export(out/"values.csv",keep)
    export(out/"contrast.csv",[dict(split=k,**a)for a in pairs])
    export(out/"bounds.csv",rows)
    result(dict(k=k,n=n,labels=n*4*BLOCKS[k],chain=float(np.max(e))))
def report(out):
    import csv
    for a in ("values","contrast","bounds"):
        rows=[v for k in GROUP for v in csv.DictReader(open(dep(k)/(a+".csv")))]
        export(out/(a+".csv"),rows)
    jobs=[json.loads((dep(k)/"result.json").read_text())for k in GROUP]
    result(dict(n=sum(x["n"]for x in jobs),labels=sum(x["labels"]for x in jobs),chain=max(x["chain"]for x in jobs)))
def plan():
    a={}
    for k in GROUP:
        sources=tuple(DIR/"wameasure"/token(k,j,i)/"done.json"for j in range(GROUP[k][1])for i in range(BLOCKS[k]))
        records=tuple(DIR/"wtbasis"/m/"done.json"for m in jobs(k))
        a[k]=Task("mx_wtgrade.py",(k,),files=S+sources+records+(DIR/"wabase"/k/"done.json",))
    a["summary"]=Task("mx_wtgrade.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:grade(sys.argv[1],out)
