"""Compare active and natural prefixes on independent simulated six-joint executions."""
from mx_ident import *
from mx_flow import digest
from mx_roll import parent
from scipy.stats import t as student
import csv

METHODS=("mask","nominal","single","direct","tangent","project","response","iter3","response1","privileged")
MODES=("dev","clean","shift")

def reference(geo,ref,tau0,method,z):
    # Rigid inverse dynamics feedforward. Apply the same q feedback, slew and position limits everywhere.
    v,a,M0,h0,M1,h1=ref
    m=.4+.2*z[0]
    ratio=m/.3
    bias=h0+ratio*(h1-h0)
    effort=bias+np.einsum("nij,nj->ni",M0+ratio*(M1-M0),a)+geo.model.dof_damping*v
    drive=effort-tau0+(plant.KD+plant.BA)*v+plant.JROT*a
    return (effort-tau0)/plant.K+drive/(plant.KP*(1+.18*z[1:7]))

def known(tr):
    g=Geometry(tr.q0)
    robot=plant.robot(.3)
    d=mj.MjData(robot)
    rows=[];pose=[];target=[]
    for t in range(500,len(tr.e),50):
        r=tr.ref[t+25]
        v=(tr.ref[t+35]-tr.ref[t+15])/.02
        a=(tr.ref[t+35]+tr.ref[t+15]-2*r)/.01**2
        M,h,*_=g.terms(r,v)
        A,b,*_=plant.terms(robot,d,r,v)
        pose.append(r);target.append(tr.ref[t])
        rows.append((v,a,M,h,A,b))
    return g,np.array(pose),np.array(target),[np.array(a) for a in zip(*rows)]

def policy(variables,z):
    g,pose,target,ref=variables
    return pose+reference(g,ref,g.g0,None,z),target

def load_block(mode,start):
    data=load_job(verify(DIR/"ident"/f"{mode}{start}"))
    path=verify(DIR/"encoder/summary")
    with np.load(path/(mode+".npz"))as d:
        preds={k:v[start:start+CHUNK]for k,v in d.items()}
    np.testing.assert_array_equal(preds["single"],data["z"])
    return data,preds

def calibrate(mode,start,out):
    d,p=load_block(mode,start)
    estimates=[]
    for i in range(CHUNK):
        lt=[]
        for j in range(3):
            q=d["q0"][i,j]
            u=commands(q,j)
            obs=d["y"][i,j]
            x={k:v[i,j]for k,v in p.items()}
            x["nominal"]=ZERO13
            x["iter3"]=iterate(q,u,obs,x["single"])
            x["response1"]=iterate(q,u,obs,x["response"],1)
            lt.append(np.stack([x[k]for k in METHODS if k!="privileged"]))
        estimates.append(lt)
        plant.robot.cache_clear()
    theta=np.stack(estimates)
    # Controller label for log-det comparator depends only on nominal candidate sensitivities.
    save(out/"estimated.npz",theta=theta,information=d["info"].argmax(1))
    result(dict(mode=mode,start=start,n=len(theta)))

def finish(arm,tr,pre,z,v,noise):
    prefix=pre[1]
    u=pre[2][-1]
    arm.restore(pre[0])
    ff,goal=policy(v,z)
    segments=[prefix];nclip=0
    for j,(f,r) in enumerate(zip(ff,goal)):
        q=arm.x[12:18]+noise[j]
        u,limited=clip_command(f+.18*(r-q),u,tr.q0)
        nclip+=limited
        segments.append(arm.step(u,tr.e[500+j*50:550+j*50]))
    a=np.concatenate(segments)
    err=np.linalg.norm(a[:,44:47]-tr.target[:,:3],axis=1)*1000
    fields=dict(xyz=rms(err),task=rms(err[500:]),pre=rms(err[:500]),stop=rms(err[1800:]),
        terminal=err[-1],clips=nclip,sat=a[:,71].sum(),speed=np.linalg.norm(a[:,18:24],axis=1).max())
    for j,b in enumerate((a,a[500:])):
        values=np.r_[rms(b[:,24:30],0),rms(b[:,32:38],0),b[:,59:71].max(0)]
        for k,v in enumerate(values):fields[f"b{24*j+k}"]=v
    return fields

def measure(mode,start,out):
    z=np.load(dep(f"fit_{mode}_{start}")/"estimated.npz")
    rows=[]
    for i in range(start,start+CHUNK):
        q,teacher=instrument(DEV_ROOT,i)
        m=.4+.2*teacher[0]
        tr=schedule("brake",q,np.zeros((2,6)),m,400,sign=(-1.)**i)
        factors=known(tr)
        noise=np.random.default_rng([DEV_ROOT,i,7231]).normal(0,.0001,size=(38,6))
        if mode=="clean":noise*=0.
        for j in range(3):
            u=commands(q,j)
            arm,a=replay(q,teacher,u,mode=="shift",True)
            pre=(arm.state(),a,u)
            for l,name in enumerate(METHODS):
                th=z["theta"][i-start,j,l] if name!="privileged" else teacher
                assert th.shape==(13,) and abs(th).max()<=1.0000001
                diff=abs(th-teacher)
                values=finish(arm,tr,pre,th,factors,noise)
                rows.append(dict(parent=i,prep=PREP[j],mode=mode,method=name,
                    proposed=int(z["information"][i-start]==j),mass_g=200*diff[0],
                    kp_pp=18*diff[1:7].mean(),damp_pp=30*diff[7:].mean(),**values))
        plant.robot.cache_clear()
    export(out/"details.csv",rows)
    result(dict(mode=mode,start=start,n=CHUNK,records=len(rows)))

def aggregate(out):
    rows=[];benefit=[];effects=[];individual=[]
    keys=["xyz","task","pre","stop","terminal","clips","sat","speed","mass_g","kp_pp","damp_pp"]
    fields=keys+[f"b{i}"for i in range(48)]
    for mode in MODES:
        data={}
        for start in range(0,DEV_N,CHUNK):
            with (dep(f"play_{mode}_{start}")/"details.csv").open() as f:
                for v in csv.DictReader(f):
                    vector=np.array([float(v[k]) for k in fields])
                    data[int(v["parent"]),v["prep"],v["method"]]=vector
                    if v["proposed"]=="1":data[int(v["parent"]),"info",v["method"]]=vector
        x=lambda a,m:np.stack([data[i,a,m]for i in range(DEV_N)])
        used=len(keys)
        for prep in (*PREP,"info"):
            for m in METHODS:
                z=x(prep,m);other=x("natural",m)
                rows.append(dict(mode=mode,prep=prep,method=m,n=len(z),
                    **dict(zip(keys,z.mean(0))),worst_mm=z[:,0].max()))
                if m in ("mask","privileged","nominal"):continue
                a=x(prep,"mask");d=x("natural","mask")
                gain=(a[:,0]-z[:,0])-(d[:,0]-other[:,0])
                motion=d[:,0]-a[:,0]
                net=other[:,0]-z[:,0]
                np.testing.assert_allclose(net,motion+gain,atol=1e-11)
                inc=(z[:,used:]>other[:,used:]+1.e-7).any(1)
                effects.append(dict(mode=mode,prep=prep,method=m,net_mm=net.mean(),read_increment_mm=gain.mean(),
                       motion_mm=motion.mean(),wins=int((net>1.e-7).sum()),bad=int(inc.sum()),
                       qualified=int((~inc&(net>1.e-7)).sum())))
                for base in ("mask","nominal","single","iter3","direct"):
                    if m==base:continue
                    w=x(prep,base);gap=w[:,0]-z[:,0]
                    charge=(z[:,used:]>w[:,used:]+1.e-7).any(1)
                    benefit.append(dict(mode=mode,prep=prep,method=m,base=base,improve_mm=gap.mean(),
                        se=gap.std(ddof=1)/np.sqrt(DEV_N),wins=int((gap>1.e-7).sum()),
                        bad=int(charge.sum()),qualified=int((~charge&(gap>1.e-7)).sum())))
    for r in benefit:
        rad=student.ppf(1-.025/len(benefit),DEV_N-1)*r["se"]
        r.update(lo=r["improve_mm"]-rad,hi=r["improve_mm"]+rad)
    export(out/"drive_means.csv",rows);export(out/"drive_pairs.csv",benefit);export(out/"probe.csv",effects)
    result(dict(roots=DEV_N,comparisons=len(benefit),executions=DEV_N*len(MODES)*len(PREP)*len(METHODS)))

def plan():
    verify_graph("encoder",True)
    files=ID_FILES+("mx_ident.py","mx_encoder.py",DIR/"encoder/summary/done.json",DIR/"ident/summary/done.json")
    jobs={}
    for i in range(0,DEV_N,CHUNK):
        for m in MODES:
            fit=f"fit_{m}_{i}"
            jobs[fit]=Task("mx_drive.py",("fit",m,i),files=files)
            jobs[f"play_{m}_{i}"]=Task("mx_drive.py",("execute",m,i),(fit,))
    jobs["summary"]=Task("mx_drive.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    path=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":aggregate(path)
    elif sys.argv[1]=="fit":calibrate(sys.argv[2],int(sys.argv[3]),path)
    else:measure(sys.argv[2],int(sys.argv[3]),path)
