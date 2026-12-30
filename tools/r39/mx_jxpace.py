"""Single real-clock run of the fixed B memory + tangent midpoint. Verify against its own fallbacks."""
from jx_tangent import *
from jx_episode import load_control,run_stream,sw_sample,plant
from concurrent.futures import ThreadPoolExecutor
from dx_duet import pack,save
from mx_flow import dep,Task,result,verify_graph
from pathlib import Path
from dx_contactctl import joint_contact
from base39 import export
import os,sys,json
B=4
def timed(out):
    models=load_control(["fuse"]);runs=[]
    with linked_worker(),ThreadPoolExecutor(1)as w,ThreadPoolExecutor(3)as p:
        w.submit(int,1).result();list(p.map(int,range(3)))
        for i in range(Z_SIZE):
            sample=sw_sample(Z_ROOT,i)
            a=run_stream(sample,models,"fuse",Z_MAIN,Z_ROOT,i,worker=w,pool=p,keep=True)
            np.testing.assert_array_equal(a["ms"][:,0]>50.,a["mask"])
            runs.append(a);plant.robot.cache_clear()
            if (i+1)%B==0:
                vals=pack(runs);runs=[]
                save(out/("c%d.npz"%(i+1-B)),**vals)
                print(i+1,vals["mask"].sum(),vals["decision"][:,5].sum(),flush=True)
    result(dict(n=Z_SIZE,method=Z_MAIN))
def repeat(first,out):
    models=load_control(["fuse","local","gru"])
    d=dict(np.load(dep("timed")/("c%d.npz"%first)))
    data=[];gaps=[];shifts=0
    for j in range(B):
        i=first+j;sample=sw_sample(Z_ROOT,i);items=[]
        for sub in (2,4):
            with linked_worker():
                late=d["mask"][j];available=bool(d["decision"][j,2])
                z=run_stream(sample,models,"fuse",Z_MAIN,Z_ROOT,i,sub=sub,replay=(late,available),keep=True)
                if sub==2:
                    gap=max(abs(z[k]-d[k][j]).max()for k in ("cmd","bank","y"))
                    assert gap<1.e-7,gap
                    gaps.append(float(gap))
                else:shifts+=int(z["decision"][5]!=d["decision"][j,5])
            group=[z["y"]]
            for who,style in (("fuse","stay"),("fuse","stack"),("gru","stack"),("local","stack")):
                ref=run_stream(sample,models,who,style,Z_ROOT,i,sub=sub,replay=(np.zeros(64,bool),True))
                if who=="fuse"and not late[:25].any():np.testing.assert_array_equal(ref["cmd"][:25],z["cmd"][:25])
                group.append(ref["y"])
            items.append(group)
        data.append(items);plant.robot.cache_clear()
    save(out/"y.npz",y=np.array(data))
    result(dict(first=first,maximum_gap=max(gaps),density_change=shifts))
def finish(out):
    steps=range(0,Z_SIZE,B)
    data=[dict(np.load(dep("timed")/("c%d.npz"%i)))for i in steps]
    cat=lambda k:np.concatenate([q[k]for q in data])
    checks=[json.loads((dep("v"+str(i))/"result.json").read_text())for i in steps]
    y=np.concatenate([np.load(dep("v"+str(i))/"y.npz")["y"]for i in steps])
    assert y.shape==(Z_SIZE,2,5,41)
    ms=cat("ms");q=cat("decision");late=cat("mask")
    ok=~late.any(1);act=q[:,5].astype(bool)
    timed=[]
    for label,v in (("elapsed",ms[...,0]),("initialization",cat("setup")),("from_cut",q[:,0]),("solver",q[:,1]),("wait1200",ms[:,24,4])):
        timed.append(dict(segment=label,n=int(v.size),median_ms=np.median(v),p99_ms=np.quantile(v,.99),maximum_ms=v.max(),
                   over50=int((v>50.).sum()),over298=int((v>298.).sum())))
    rows=[]
    for b,ref in enumerate(("self","fuse_stay","fuse_stack","gru_stack","local_stack")):
        z=y[:,:,0];base=y[:,:,b];delta=z-base
        a=joint_contact(z[...,:40],base[...,:40])
        flags={k:int(u.any(1).sum())if k in ("over5","burden")else int(u.all(1).sum())for k,u in a.items()}
        passes=a["joint"].all(1)&ok&act
        rows.append(dict(reference=ref,n=len(z),**flags,timely_joint=int(passes.sum()),timely_task=int((ok&act&a["task"].all(1)).sum()),
                  large=int((passes&(delta[...,1]<-.01).all(1)).sum()),full_N=base[...,0].mean(),slide_N=base[...,1].mean(),
                  xy_mm=base[...,3].mean(),peak_N=base[...,4].mean(),instant_N=base[...,40].mean()))
    export(out/"times.csv",timed);export(out/"results.csv",rows)
    result(dict(seed=Z_ROOT,method=Z_MAIN,n=Z_SIZE,packets=int(late.size),late=int(late.sum()),complete=int(ok.sum()),
         available=int(q[:,2].sum()),accepted=int(q[:,3].sum()),nonzero=int(q[:,4].sum()),applied=int(act.sum()),
         cancelled=int(q[:,8].sum()),maximum_gap=max(v["maximum_gap"]for v in checks),density_change=sum(v["density_change"]for v in checks)))
def plan():
    verify_graph("jxangles",True)
    jobs={"timed":Task("mx_jxpace.py",("timed",),files=Z_FILES,cpu=5)}
    for i in range(0,Z_SIZE,B):jobs["v"+str(i)]=Task("mx_jxpace.py",(i,),("timed",))
    jobs["summary"]=Task("mx_jxpace.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="timed":timed(out)
    elif key=="summary":finish(out)
    else:repeat(int(key),out)
