"""Same YV actions, replace only the predicted sensor response. Never fit to measured suffixes."""
from mx_yvexec import *
from mx_wtroutes import replay
from zp_move import ensemble
from dx_contactctl import joint_contact
def run(r,i,reps=10):
    with np.load(verify(DIR/"yvplan"/tag(r,i))/"locked.npz")as f:d=dict(f)
    m=load_control(["fuse"]);weights=weigh();n=ensemble("joint")
    s=sw_sample(r,i);plans=[];drift=[]
    for h,w in enumerate(weights):
        a,k=collect(s,m,w[0],r,i,0);np.testing.assert_array_equal(k["cmd"],d["cmd"][h])
        v=record(a,k,n)[0];u=controls(sim(v,log=True))
        z=(T@d["alpha"][h,0]).reshape(39,6)
        p,c=replay(v,u);t,wires=replay(v,c+z)
        H=t-p
        assert abs(H[:6]).max()<1.e-9
        H[:6]=0.
        plans.append((z,H));drift.append(float(abs(wires-c-z).max()))
    readings=[];commands=[]
    for h,w in enumerate(weights):
        z,H=plans[h]
        for rep in range(reps):
            for den in (2,4):
                q=evaluate(s,m,w[0],r,i,0,den,rep,z,H,d["raw"][h].astype(float))
                readings.append(q["y"]);commands.append(q["cmd"])
    # This reference replay is read only after the new run, and never feeds a plan.
    wires=np.stack(commands).reshape(3,reps,2,64,6)
    errors=[];gap=0.
    for h,w in enumerate(weights):
        for rep in range(reps):
            for den in (2,4):
                base=episode(s,m,w[0],r,i,0,wrap(d["ref"][h,0]),sub=den,rep=rep)
                k=wires[h,rep,den//2-1]-base["cmd"]
                gap=max(gap,float(abs(k[:30]).max()))
                errors.append(float(np.mean((k[25:]-plans[h][0])**2)**.5))
    plant.robot.cache_clear();assert gap<1.e-10 and np.isfinite(readings).all()
    return dict(y=np.stack(readings).reshape(3,reps,2,40),error=np.array(errors).reshape(3,reps,2),gap=gap,projection=max(drift))
def plan():
    f=SOURCE+("mx_wtroutes.py","mx_yvexec.py","zp_move.py",TOP/"experiments/r39/yy_loop.md",DIR/"yyforward/summary/done.json")
    q={tag(r,i):Task("mx_yyclosed.py",(r,i),files=f+(DIR/"yvplan"/tag(r,i)/"done.json",))for r,i in POP}
    old=tuple(DIR/"yvexec"/tag(r,i)/"done.json"for r,i in POP)
    q["summary"]=Task("mx_yyclosed.py",("summary",),tuple(q),files=(*old,DIR/"yvgrade/summary/done.json"));return q
def grade(out):
    raw=[];errors=[];lead=[];clips=[]
    for r,i in POP:
        with np.load(dep(tag(r,i))/"act.npz")as f,np.load(verify(DIR/"yvexec"/tag(r,i))/"repeated.npz")as ref:
            raw.append(np.stack((ref["y"][...,0,:],ref["y"][...,2,:],f["y"]),-2))
            errors.append(np.stack((ref["error"][...,0],f["error"]),-1))
            lead.append(float(f["gap"]));clips.append(float(f["projection"]))
    x=np.stack(raw);e=np.stack(errors);rows=[]
    assert x.shape==(144,3,10,2,3,40)and e.shape==(144,3,10,2,2)
    for group,h in (("all",np.ones(144,bool)),("known",np.arange(144)%4<2),("novel",np.arange(144)%4>=2)):
        for name,sl in (("initial",slice(0,2)),("all",slice(0,10))):
            a=x[h,:,sl];b=a[...,:1,:];v=a[...,1:,:]
            p=joint_contact(v,b);g=b[...,1]-v[...,1]
            ok=p["joint"].all((1,2,3))
            for j,k in enumerate(("coarse","finite")):
                q=ok[:,j];z=ok[:,1-j]
                rows.append(dict(group=group,subset=name,method=k,n=len(q),joint=int(q.sum()),only=int((q&~z).sum()),
                  task=int(p["task"][...,j].all((1,2,3)).sum()),high=int(p["over5"][...,j].any((1,2,3)).sum()),
                  large=int((q&(g[...,j]>.01).all((1,2,3))).sum()),cells=int(p["joint"][...,j].sum()),
                  wire_urad=float(e[h,:,sl,: ,j].mean()*1.e6),slide_mN=float(g[...,j].mean()*1.e3)))
    export(out/"scores.csv",rows)
    result(dict(n=len(x),calls=8640,baselines=8640,gap=max(lead),projection=max(clips)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:]);v=run(r,i)
        np.savez(out/"act.npz",**v);result(dict(r=r,i=i,gap=v["gap"]))
