"""Repair prefix indexing in ofworld. Rehearse each command under three different hidden-drive hypotheses at the same observed cut."""
from mx_ofdata import *
from mx_flow import verify
CHECKS=(4060021,4060022)
SETS={**{k:DATA[k] for k in ("train","cal")},"check1":(CHECKS[0],72),"check2":(CHECKS[1],72)}
WIDTH=6
SIG_W=OF_INPUT+("mx_ofdata.py",DIR/"nrdata/summary/done.json")
def counter(packet,m,moves):
    # Same legal history. Never pass the true coefficient, change time or future disturbances.
    variants=[]
    for g in HYPOTHESES:
        world=candidates(packet[0],m[1]["fuse"],m[3],g)[0]
        cache={};terms=[]
        for k,z in enumerate(moves):
            if z.tobytes()not in cache:
                v=replay_horizon(world,z,trace=True)
                wave=v["history"][:,12:24];value=extend(v["y"],packet[1])
                if not k:x0=wave;v0=value
                a=signature(x0,wave,packet[1][1][1:])[:,:10]
                # Include load levels and response curvature from command to feedback.
                t=np.column_stack((v0[6:18],v0[18:30],value[6:18]-v0[6:18],value[18:30]-v0[18:30],a))
                cache[z.tobytes()]=t
            terms.append(cache[z.tobytes()])
        variants.append(np.stack(terms))
    return np.stack(variants,1)
def ids(part):return [f"{part}_{j}"for j in range(0,SETS[part][1],WIDTH)]
def work(part,j,out):
    m=load_control(["fuse"]);w=bundles();xs=[];ys=[];gaps=[]
    seed=SETS[part][0]
    for a in range(j,j+WIDTH):
        if part.startswith("check"):
            nr.DATA["dev"]=(seed,72)
            x,y=nr.sample("dev",a,m,w);i=a
        else:
            i=nr.index(part,a);p=verify(DIR/"nrdata"/(part+str(a//3*3)))
            with np.load(p/"legal.npz")as f:x={k:f[k][a%3]for k in f}
            with np.load(p/"truth.npz")as f:y={k:f[k][a%3]for k in f}
        s=sw_sample(seed,i)
        pkt,_,h,at,cmd=origin(s,m,w,seed,i)
        assert h==x["hyp"]and y["parent"]==i
        np.testing.assert_array_equal(at[0],x["obs"]);np.testing.assert_array_equal(at[1],x["hidden"])
        x["counter"]=counter(pkt,m,x["moves"])
        err=abs(x["counter"][:,h,:,4:]-x["features"][:,0,:,:10]).max()
        gaps.append(err);assert err<1.e-8
        xs.append(x);ys.append(y);plant.robot.cache_clear()
    save(out/"legal.npz",**pack(xs));save(out/"truth.npz",**pack(ys))
    result(dict(part=part,offset=j,gap=float(max(gaps)),n=WIDTH,executed=sum(int(v["calls"])for v in ys)if part.startswith("check")else 0))
def read_w(part,labels=False):
    blocks=[]
    for k in ids(part):
        with np.load(verify(DIR/"ofbranch"/k,False)/("truth.npz"if labels else"legal.npz"))as a:blocks.append(dict(a))
    return {k:np.concatenate([b[k]for b in blocks])for k in blocks[0]}
def close_w():
    obj={}
    for part,(root,n)in SETS.items():
        q=[json.loads((dep(k)/"result.json").read_text())for k in ids(part)]
        assert n==sum(t["n"]for t in q)
        obj[part]=dict(root=root,n=n,gap=max(t["gap"]for t in q),executed=sum(t["executed"]for t in q))
    result(dict(sets=obj,scenarios=HYPOTHESES))
def plan():
    jobs={k:Task("mx_ofbranch.py",(part,int(k.split("_")[1])),files=SIG_W)for part in SETS for k in ids(part)}
    jobs["summary"]=Task("mx_ofbranch.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":close_w()
    else:work(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
