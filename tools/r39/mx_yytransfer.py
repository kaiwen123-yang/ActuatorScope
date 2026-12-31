"""Sensitivity diagnostic for B after selection. Separates paired ground truth from current observations."""
from mx_yyrepeat import *
from mx_flow import TOP
LABEL=("hold","ideal","online","physical","middle","first","second","average","same")
SEG=8
def fork(rep,r):
    packet=[]
    def env(*args):
        o=init_world(*args);o.c["noise"][25:64]=draw(r,ID,rep)
        read=o.sensed
        def capture(t):
            y=read(t);packet.append(y.copy());return y
        o.sensed=capture
        return o
    return packet,(bound(f,init_world=env)for f in (episode,privileged,evaluate))
def paired(rep,s,m,w,r,arm,d,z):
    trace,(neutral,ideal,causal)=fork(rep,r)
    b=neutral(s,m,w,r,arm,0,wrap(np.zeros((39,6))),sub=d,rep=0)
    y,u=ideal(s,m,w,r,arm,d,0,b["cmd"],z)
    assert len(trace)==128
    raw=np.stack(trace).reshape(2,64,12)
    delta=raw[1,25:]-raw[0,25:]
    assert not delta[:6].any() and np.array_equal(u[:30],b["cmd"][:30])
    return b,y,u,delta,causal
def prior(j,h,d,rep):
    e=17*(rep//17)
    with np.load(verify(DIR/"yyrepeat"/unit(h,d,e))/"observed.npz")as f:
        return f["y"][rep-e,j,[0,4,1,2]]
def block(h,d,t,length=SEG):
    r,i,s,*_=prepare("dev",ID);z,H,P,R,_=inputs()
    m=load_control(["fuse"]);a=weigh();w=a[h][0]
    Y=[];errors=[];gaps=[]
    for j,arm in enumerate(keys(i)):
        old=np.stack([paired(b,s,m,a[0][0],r,arm,2,z[j])[3]for b in (0,1)])
        scores=[];stats=[]
        for rep in range(t,t+length):
            b,y,u,D,causal=paired(rep,s,m,w,r,arm,d,z[j])
            row=[b["y"],y];e=[]
            for k,F in zip(LABEL[2:],(H[j],P[j],(H[j]+P[j])*.5,old[0],old[1],old.mean(0),D)):
                q=causal(s,m,w,r,arm,0,d,0,z[j],F,R[j],"static"if k=="same"else"full")
                row.append(q["y"])
                wire=q["cmd"]-u;delta=(F-D)[6:]
                assert not wire[:30].any()
                rms=lambda x:float(np.mean(x**2)**.5)
                e.append([1.e6*rms(delta[:,:6]),1.e3*rms(delta[:,6:]),1.e6*rms(wire[30:]),1.e6*abs(wire).max()])
            a1=np.stack(row)
            gaps.append([abs(prior(j,h,d,rep)-a1[:4]).max(),abs(a1[1]-a1[-1]).max(),abs(wire).max()])
            scores.append(a1);stats.append(e)
        Y.append(scores);errors.append(stats)
    plant.robot.cache_clear()
    gap=np.max(gaps,axis=0)
    assert gap[0]<1.e-7 and np.isfinite(errors).all()and np.isfinite(Y).all(),gap
    return dict(y=np.array(Y),errors=np.array(errors),gap=gap)
def cases():return [(h,d,t)for h in range(3)for d in (2,4)for t in range(2,34,SEG)]
def name(h,d,t):return f"c{h}d{d}b{t}"
def plan():
    files=tuple(dict.fromkeys((*plan_input(),"mx_yyrepeat.py","mx_yyfinite.py","dx_duet.py","dx_temporal.py","zk_io.py","mx_yadirect.py",
        "yc_feedback.py",TOP/"experiments/r39/yy_transfer.md",DIR/"yyrepeat/summary/done.json",DIR/"yyaxis/summary/done.json")))
    q={name(*x):Task("mx_yytransfer.py",x,files=files)for x in cases()}
    q["summary"]=Task("mx_yytransfer.py",("summary",),tuple(q));return q
def plan_input():
    import mx_yyrepeat as u
    return u.plan()[unit(0,2,0)].files+tuple(DIR/"yyrepeat"/unit(*a)/"done.json"for a in groups())
def grade(out):
    data={a:dict(np.load(dep(name(*a))/"draws.npz"))for a in cases()}
    def assemble(k):
        return np.stack([np.concatenate([data[h,d,t][k]for t in range(2,34,SEG)],1)for h in range(3)for d in (2,4)])
    Y=assemble("y");err=assemble("errors")
    assert Y.shape==(6,2,32,len(LABEL),40)and err.shape==(6,2,32,len(LABEL)-2,4)
    p=joint_contact(Y,Y[...,:1,:]);g=Y[...,:1,1]-Y[...,1]
    ok=p["joint"].all((0,1));big=(p["joint"]&(g>.01)).all((0,1))
    scores=[];errors=[]
    for j,k in enumerate(LABEL):
        z=ok[:,j];prime=ok[:,1]
        scores.append(dict(method=k,n=len(z),task=int(p["task"][...,j].all((0,1)).sum()),
               complete=int(z.sum()),large=int(big[:,j].sum()),with_ideal=int((prime&z).sum()),only_here=int((~prime&z).sum()),
               lost_ideal=int((prime&~z).sum()),high=int(p["over5"][...,j].any((0,1)).sum()),
               cells=int(p["joint"][...,j].sum()),slide_mN=g[...,j].mean()*1000.,worst_mN=g[...,j].min()*1000.))
        if j<2:continue
        for h,q in enumerate(("position_urad","current_mA","wire_urad","maximum_urad")):
            v=err[...,j-2,h]
            errors.append(dict(method=k,quantity=q,n=v.size,mean=v.mean(),median=np.median(v),p95=np.quantile(v,.95),worst=v.max()))
    export(out/"scores.csv",scores);export(out/"errors.csv",errors)
    e=np.max([v["gap"]for v in data.values()],0)
    result(dict(index=ID,systems=1,draws=32,methods=list(LABEL),logical=int(np.prod(Y.shape[:-1])),
           calibration_runs=len(cases())*8,reproduced=e[0],counterfactual_score=e[1],counterfactual_command=e[2]))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        h,d,t=map(int,sys.argv[1:]);v=block(h,d,t)
        np.savez(out/"draws.npz",**v);result(dict(h=h,d=d,t=t,logical=int(np.prod(v["y"].shape[:-1]))))
