"""Four no-future finite response predictors for the fixed YY actions; all scores come after prediction."""
from mx_yywire import inputs,RATIO,keys,init_world,clip_command,T,plant,DIR,TOP,verify,Task,result,dep,export,np,Path,os,sys
from mx_yameter import load_control,weigh,ensemble,models,collect,prep_code,compute,packet
from mx_wtroutes import replay
import mx_yywire,mx_yadirect
LABEL=("estimate","physics","finite","plus","shift","shift_plus")
def bank():
    return load_control(["fuse"]),weigh()[0][0],ensemble("joint"),models("tangent")
def predict(w,u,anchor,A,B,P):
    z=(T@A).reshape(39,6)
    def finite(v):
        m,t=replay(w,v)
        return np.stack([replay(w,t+f*z)[0]-m for f in RATIO])
    L=RATIO[:,None,None]*(B@A)[None]
    G=RATIO[:,None,None]*(P@A)[None]
    a=finite(u);b=finite(anchor)
    x=np.stack((L,G,a,a+(L-G),b,b+(L-G)),1)
    assert abs(x[:,:,:6]).max()<1.e-8 and np.isfinite(x).all()
    return x
def actual(env,cmd,hold,q0,A):
    for j,c in enumerate(cmd):env.advance(j,c)
    st=env.o.state();z=(T@A).reshape(39,6)
    def log(v):
        env.o.restore(st)
        y=env.o.step(np.repeat(v,50,axis=0),env.c["env"][1250:3200])
        return np.column_stack((y[::50,12:18],y[::50,24:30]))
    obs=[]
    for ref in hold:
        u=ref[:,43:49];base=log(u);t=[]
        for f in RATIO:
            seq=[];p=cmd[-1]
            for c in u+z*f:
                p,_=clip_command(c,p,q0);seq.append(p)
            t.append(log(np.stack(seq))-base)
        obs.append(t)
    return np.array(obs)
def member(i,bk):
    m,w,n,reader=bk
    r,j,s,cmd,hold,_,A,_,B,P,_,_=inputs(i)
    scores=[]
    with np.load(verify(DIR/"ybpredict/joint")/"dev.npz")as f:anchors=f["z"][i,:,:,43:49].astype(float)
    for h,arm in enumerate(keys(j)):
        a,d=collect(s,m,w,r,arm,prep_code("dev",i));np.testing.assert_array_equal(cmd[h],d["cmd"])
        env=compute(packet(a,d,n),reader)
        v=env[0][0];u=env[-1]["integrated"][:,43:49]
        out=predict(v,u,anchors[h],A[h],B[h],P[h])
        world=init_world(s,r,arm,2,0)
        try:target=actual(world,cmd[h],hold[h],s[0]["ref"]["q"],A[h])
        finally:world.reset_parameters()
        diff=target[:,:,None]-out[None]
        scores.append(np.mean(diff[:,:,:,6:].reshape(2,5,len(LABEL),33,2,6)**2,(3,5)))
    plant.robot.cache_clear()
    return np.stack(scores)
def plan():
    a=mx_yywire.plan();d=mx_yadirect.plan()
    q={}
    for i in range(0,96,4):
        name="p"+str(i)
        files=tuple(dict.fromkeys((*a[name].files,*d["dev"+str(i//12*12)].files,"mx_yywire.py","mx_wtroutes.py",
            "mx_yadirect.py",TOP/"experiments/r39/yy_forward.md",DIR/"yywire"/name/"done.json",DIR/"yywire/summary/done.json")))
        q[name]=Task("mx_yyforward.py",(i,),files=files)
    q["summary"]=Task("mx_yyforward.py",("summary",),tuple(q));return q
def check(i,a):
    with np.load(verify(DIR/"yywire"/("p"+str(i)))/"readings.npz")as f:prev=f["e"]
    gap=float(abs(a[...,:2,:]-prev[...,1:3,:]).max())
    assert gap<1.e-15,gap
    return gap
def report(out):
    allx=[];gaps=[]
    for i in range(0,96,4):
        with np.load(dep("p"+str(i))/"forward.npz")as f:a=f["e"]
        gaps.append(check(i,a));allx.append(a)
    e=np.concatenate(allx);assert e.shape==(96,2,2,5,len(LABEL),2)
    rows=[];I=np.arange(96)
    for g,idx in (("all",I),("novel",I[I%4>=2]),("known",I[I%4<2]),("selected",[45])):
        for j,k in enumerate(RATIO):
            for c,(kind,ratio)in enumerate((("urad",1.e6),("mA",1.e3))):
                q=e[idx,:,:,j,:,c]
                r=np.sqrt(q.mean((1,2)))*ratio
                for l,n in enumerate(LABEL):
                    v=r[:,l];ref=r[:,0]
                    rows.append(dict(group=g,factor=k,unit=kind,method=n,n=len(v),average=v.mean(),median=np.median(v),
                            p90=np.quantile(v,.9),lower=int((v<ref).sum()),higher=int((v>ref).sum())))
    export(out/"errors.csv",rows)
    result(dict(n=len(e),predictions=192*5*len(LABEL),physical_rechecks=384*6,gap=max(gaps),rows=len(rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        i=int(sys.argv[1]);bk=bank()
        e=np.stack([member(k,bk)for k in range(i,i+4)])
        g=check(i,e);np.savez(out/"forward.npz",e=e);result(dict(first=i,n=len(e),gap=g))
