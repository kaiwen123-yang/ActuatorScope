"""Compute alternative offers for two independent cohorts. The scorer cannot influence design or reruns."""
from nr_actions import *
TEST=(4050021,4050022)
N=72
TR_FILES=FILES+("mx_nrdata.py",DIR/"nrdata/summary/done.json")
def scene(root,i):
    s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    q=[]
    for j in range(3):
        packet,_,h,late,issued=origin(s,m,w[j][0],root,i)
        info=derivatives(worlds(packet,m))
        z=[]
        for route in (h,0):
            if route==0 and z and h==0:z.append(z[0]);continue
            moves,gain=menu(packet,info,route,False)
            # The masked decision uses the earlier observation and unchanged gain hypothesis.
            at=packet[2]if z else late
            z.append(synthesize(packet,info,route,at,moves,gain))
        # Even if the class is zero, withhold the late reported state in the masked branch.
        v=pack(z)
        v["obs"][1]=packet[2][0];v["hidden"][1]=packet[2][1]
        q.append(dict(**v,cmd=issued,early_a=packet[2][0],early_h=packet[2][1]))
    plant.robot.cache_clear()
    return pack(q)
def job(root,i,stage):return f"{stage}{root}_{i}"
def execute(root,i,d):
    s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    buf=[];runs=checks=0;changes=0
    for j in range(3):
        outputs=[]
        for rep in (0,1):
            for sub in (2,4):
                cache={};groups=[]
                for route in (0,1):
                    records=[]
                    for k,move in enumerate(d["moves"][j,route]):
                        key=move.tobytes()
                        if key not in cache:
                            z=capture(s,m,w[j][0],root,i,move,rep,sub);runs+=1
                            if not cache:
                                base=z
                                if sub==2:np.testing.assert_array_equal(z["cmd"][:25],d["cmd"][j])
                            else:checks+=1
                            detail,gap=paired(base,z)
                            cache[key]=dict(y=z["scores"],terms=detail,edit=abs(z["cmd"]-base["cmd"]).max(),gap=gap)
                        records.append(cache[key])
                    groups.append(pack(records))
                outputs.append(pack(groups))
        buf.append({k:v.reshape(2,2,*v.shape[1:])for k,v in pack(outputs).items()})
    plant.robot.cache_clear()
    return dict(**pack(buf),calls=runs,checks=checks)
def block(root,i,k,out):
    if k=="d":
        a=scene(root,i)
        assert all(np.isfinite(v).all()for v in a.values())
        save(out/"legal.npz",**a)
        result(dict(seed=root,parent=i))
    else:
        a=execute(root,i,dict(np.load(dep(job(root,i,"d"))/"legal.npz")))
        assert all(np.isfinite(v).all()for v in a.values())
        save(out/"truth.npz",**a)
        result(dict(seed=root,parent=i,runs=a["calls"],matched=a["checks"],gap=a["gap"].max().item()))
def close():
    meta={}
    for root in TEST:
        v=[json.loads((dep(job(root,i,"t"))/"result.json").read_text())for i in range(N)]
        assert [a["parent"]for a in v]==list(range(N))
        meta[str(root)]=dict(n=N,runs=sum(q["runs"]for q in v),checks=sum(q["matched"]for q in v),
                     error=max(q["gap"]for q in v),logical=N*3*2*2*2*K_DEPLOY)
    result(dict(groups=meta,names=NAMES[:K_DEPLOY],seeds=[43201,43202,43203]))
def plan():
    verify_graph("nrdata",True)
    tasks={job(r,i,"d"):Task("mx_nrtrial.py",("d",r,i),files=TR_FILES)for i in range(N)for r in TEST}
    for i in range(N):
        for r in TEST:tasks[job(r,i,"t")]=Task("mx_nrtrial.py",("t",r,i),(job(r,i,"d"),))
    tasks["summary"]=Task("mx_nrtrial.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":close()
    else:block(int(sys.argv[2]),int(sys.argv[3]),key,out)
