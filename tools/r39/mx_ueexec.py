"""Score frozen trajectories. Actual natural trajectory is only read here, after the full plan bank was signed."""
from mx_ueplan import POP,FUE,TOP,DIR,Task,dep,verify,tag,os,sys,Path,result,np,json,load_control,weigh,sw_sample,plant,init_world,controller,amend,NAMES
from mx_udref import METHODS as REF
from zk_io import report
from mx_vfpaired import actual
METRIC=np.r_[0:6,16:40]
ALL=(*REF,*NAMES)
EF=FUE+("mx_udref.py","mx_ueexec.py","dx_contactctl.py","dx_phase.py","zk_io.py","mx_vfpaired.py",
       DIR/"udref/summary/done.json",DIR/"ueplan/summary/done.json")
def asset(g,r,i):return DIR/g/tag(r,i)/"done.json"
def real(s,m,w,r,i,rep,den,z):
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,den,rep);logs=[];flags=[];signals=[];wire=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if not k:a.start_step(y,s[0]["d"]["m0"],s[3])
            u,_,q,hit=a.step(k,y)
            if k<63 and z[k+1].any():hit=amend(a,u,z[k+1])or hit
            wire.append(u);signals.append(q);flags.append(hit);logs.append(env.advance(k,u))
    finally:env.reset_parameters()
    score,_=report(a,logs,signals,flags,wire)
    v=np.vstack(logs);q=v[:1650]
    return dict(y=score,wire=np.stack(wire),suffix=actual(v,a.ref["request"]),peak=q[:,59:71].max(0),
                used=(q[:,np.r_[24:30,32:38]]**2).sum(0)/50.)
def state(r,i,views=3):
    k=tag(r,i)
    with np.load(verify(DIR/"ueplan"/k)/"plan.npz")as f:p=dict(f)
    with np.load(verify(DIR/"udref"/k)/"scores.npz")as f:old=dict(f)
    s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh()
    rows=[];count=0;gap=0.;calc=0.;prefix=0.
    for l in range(views*4):
        h=l//4;rep=l%4//2;den=(2,4)[l%2]
        control=lambda z:real(s,m,w[h][0],r,i,rep,den,z)
        natural=control(np.zeros((64,6)));baseline=old["y"][h,l%4]
        gap=max(gap,float(abs(natural["y"][METRIC]-baseline[0,METRIC]).max()),float(abs(natural["wire"]-old["wire"][h,l%4]).max()))
        cache={};current=[]
        for j,z in enumerate(p["moves"][l]):
            key=z.tobytes()
            if key not in cache:
                cache[key]=control(np.vstack((p["prefix"][l],z)));count+=1
            b=cache[key]
            if not j:base=b
            prefix=max(prefix,float(abs(b["wire"][:33]-p["wire"][l]).max()),float(abs(b["wire"][:38]-base["wire"][:38]).max()),
              float(abs(b["wire"][:30]-natural["wire"][:30]).max()))
            current.append(b)
        y=np.stack([b["y"]for b in current]);suffix=np.stack([b["suffix"]for b in current])
        left=31.*natural["suffix"][6:18]**2+natural["used"]-base["used"]
        limit=np.minimum(31.*base["suffix"][6:18]**2,left)
        peak=np.minimum(base["y"][28:40],natural["y"][28:40])
        calc=max(calc,float(abs(y[:,16:28]**2-(base["used"]+31.*suffix[:,6:18]**2)/64.).max()))
        budget_violation=((31*suffix[:,6:18]**2-limit)>64.*(2*np.minimum(natural["y"][16:28],base["y"][16:28])*1.e-7+1.e-14)).any(-1)
        peak_violation=(y[:,28:40]>peak+1.e-7).any(-1)
        match=((y[:,16:40]-np.minimum(base["y"][16:40],natural["y"][16:40]))>1.e-7).any(-1)
        assert np.array_equal(peak_violation|budget_violation,match)
        rows.append(dict(y=np.concatenate((baseline,y)),suffix=suffix,left=left,newlimit=limit,
              actual_peak=peak,used=base["used"],earlier=base["peak"],natural_used=natural["used"],
              dual_violation=match,tail_increase=(y[:,16:40]>base["y"][16:40]+1.e-7).any(-1),
              wire=np.stack([b["wire"]for b in current])))
    plant.robot.cache_clear()
    assert max(gap,calc,prefix)<1.e-8,(gap,calc,prefix)
    d={k:np.stack([x[k]for x in rows])for k in rows[0]}
    assert np.isfinite(d["y"]).all()
    return d,dict(n=len(rows),calls=count,natural=len(rows),gap=gap,budget=calc,prefix=prefix)
def plan():
    q={tag(r,i):Task("mx_ueexec.py",(r,i),files=EF+(asset("ueplan",r,i),asset("udref",r,i)))for r,i in POP}
    q["summary"]=Task("mx_ueexec.py",("summary",),tuple(q));return q
def join(out):
    a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
    result(dict(n=len(a),methods=ALL,calls=sum(x["calls"]for x in a),natural=sum(x["natural"]for x in a),
       logical=sum(x["n"]for x in a)*len(NAMES),**{k:max(x[k]for x in a)for k in ("gap","budget","prefix")}))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":join(out)
    else:
        r,i=map(int,sys.argv[1:]);d,b=state(r,i);np.savez(out/"real.npz",**d);result(b)
