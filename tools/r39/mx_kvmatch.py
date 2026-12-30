"""Fresh paired audit of state-head specificity. Same training parents, identical planner and input channels."""
from mx_kvcauses import *
from mx_kvest import read_state
from kv_predict import load_r
from mx_kvpeak import read_peak
from jx_episode import sw_sample
import json
K_ROOT=4030033
K_SIZE=72
TYPES=("hybrid","flat")
NAMES=("shared_stay","shared_late","flat_stay","flat_late","gru_stack","local_stack")
LINKS=((1,3),(0,2),(1,0),(3,2),(1,4),(1,5))
def weigh():
    setup(43201)
    # Use exactly the same recurrent model and candidate filter for the two state heads within each seed.
    out=[]
    for seed in (43201,43202,43203):
        a=load_r("hybrid",seed);b=read_peak("late_time",seed)
        out.append([(read_state(k,seed),a,b)for k in TYPES])
    return out

def design(i,m,w):
    sample=sw_sample(K_ROOT,i);rows=[]
    for seed in w:
        z=[]
        for weights in seed:
            agent=controller(sample,m,weights);env=init_world(sample,K_ROOT,i,2)
            pre=[]
            try:
                for k in range(20):
                    y=env.sensed(k)
                    if not k:agent.start_step(y,sample[0]["d"]["m0"],sample[3])
                    agent.past_xy.append(agent.geom.terms(y[:6])[4][:2].copy())
                    u=agent.step(k,y)[0];pre.append(u)
                    if k<19:env.advance(k,u)
            finally:env.reset_parameters()
            packet=seal(agent)
            table,gain,mat,early,prefix,_=bank(packet,m[1]["fuse"],m[3])
            z.append(dict(table=table,gain=gain,mat=mat,early=early[0],memory=early[1],
                      past=prefix[0],peak=prefix[1],cmd=np.stack(pre)))
        rows.append(pack(z))
    plant.robot.cache_clear();return pack(rows)
def assess(i,m,w,d):
    sample=sw_sample(K_ROOT,i);rows=[];checks=0
    for rep in (0,1):
        for sub in (2,4):
            base=[run_stream(sample,m,key,"stack",K_ROOT,i,rep,sub,(np.zeros(64,bool),True))for key in ("gru","local")]
            states=[];used=[]
            for j,seed in enumerate(w):
                records=[];actions=[]
                for r,weights in enumerate(seed):
                    f=lambda name:d[name][j,r]
                    q=(f("table"),f("gain"),f("mat"),(f("early"),f("memory")),(f("past"),f("peak")),0.)
                    a=episode(sample,m,weights,K_ROOT,i,rep,sub)
                    b=episode(sample,m,weights,K_ROOT,i,rep,sub,method="late",prepared=q)
                    np.testing.assert_array_equal(a["cmd"][:25],b["cmd"][:25])
                    np.testing.assert_array_equal(a["proof"],b["proof"])
                    if sub==2:np.testing.assert_array_equal(a["cmd"][:20],f("cmd"))
                    checks+=1
                    records.extend([a["y"],b["y"]]);actions.extend([False,abs(a["cmd"]-b["cmd"]).max()>1.e-10])
                states.append(np.stack(records+[v["y"]for v in base]));used.append(actions)
            rows.append(dict(y=np.stack(states),use=np.array(used)))
    plant.robot.cache_clear()
    out={k:v.reshape(2,2,*v.shape[1:])for k,v in pack(rows).items()}
    return dict(out,checks=checks)
def runblock(i,key,out):
    m=load_control(("fuse","gru","local"));w=weigh()
    if key=="design":v=design(i,m,w)
    else:v=assess(i,m,w,dict(np.load(dep("d"+str(i))/"d.npz")))
    assert all(np.isfinite(a).all()for a in v.values())
    save(out/("d.npz"if key=="design"else"t.npz"),**v)
    result(dict(parent=i))
def score_match(out):
    v=pack([dict(np.load(dep("t"+str(i))/"t.npz"))for i in range(K_SIZE)])
    y=v["y"];assert y.shape==(K_SIZE,2,2,3,6,41)
    rows=[];controls=[];tests=[];pairs=[]
    for g,ids in (("all",np.arange(K_SIZE)),("unseen",np.flatnonzero(np.arange(K_SIZE)%4>=2))):
        z=y[ids]
        for j,name in enumerate(NAMES):
            for k,s in enumerate((43201,43202,43203)):
                a=z[:,:,:,k,j]
                rows.append(dict(group=g,method=name,seed=s,n=len(a),instant_N=a[...,40].mean(),
                            full_N=a[...,0].mean(),slide_N=a[...,1].mean(),xy_mm=a[...,3].mean(),peak_N=a[...,4].mean()))
        for j,b in LINKS:
            a=z[:,:,:,:,j];ref=z[:,:,:,:,b];q=a-ref
            flags=joint_contact(a[...,:40],ref[...,:40])
            for k,s in enumerate((43201,43202,43203)):
                counts={label:int(f[...,k].any(2).sum())if label in ("burden","over5")else int(f[...,k].all(2).sum())for label,f in flags.items()}
                controls.append(dict(group=g,method=NAMES[j],reference=NAMES[b],seed=s,n=len(a),conditions=2*len(a),
                      **counts,large=int((flags["joint"][...,k].all(2)&(q[...,k,1]<-.01).all(2)).sum())))
            for col,name in ((40,"instant_N"),(0,"full_N"),(1,"slide_N"),(3,"xy_mm"),(4,"peak_N")):
                tests.append((dict(group=g,method=NAMES[j],reference=NAMES[b],metric=name),q[...,col].mean((1,2,3))))
    for row,delta in tests:
        h=student.ppf(1.-.025/len(tests),len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
        pairs.append(dict(**row,n=len(delta),delta=delta.mean(),lo=delta.mean()-h,hi=delta.mean()+h,lower=int((delta<0).sum())))
    for tag,table in (("scores",rows),("controls",controls),("pairs",pairs)):export(out/(tag+".csv"),table)
    result(dict(seed=K_ROOT,n=K_SIZE,tests=len(tests),prefix_checks=int(v["checks"].sum()),runs=K_SIZE*4*(3*4+2),
                seeds=[43201,43202,43203],arms=NAMES))
def plan():
    for k in ("kvcounter","kvpeak","kvest"):verify_graph(k,True)
    files=LIVE_FILES+("mx_kvcauses.py","mx_kvcounter.py",DIR/"kvcounter/summary/done.json")
    jobs={"d"+str(i):Task("mx_kvmatch.py",("design",i),files=files)for i in range(K_SIZE)}
    for i in range(K_SIZE):jobs["t"+str(i)]=Task("mx_kvmatch.py",("test",i),("d"+str(i),))
    jobs["summary"]=Task("mx_kvmatch.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":score_match(out)
    else:runblock(int(sys.argv[2]),key,out)
