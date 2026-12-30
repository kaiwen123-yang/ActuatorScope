"""Generate deployable action-conditioned traces. Never serialize a post-cut packet with model inputs."""
from lh_space import *
from kv_feedback import measured
SPLITS={"fit":(4040011,288),"cal":(4040012,72),"check":(4040013,72)}
BLOCK=4
def index(part,k):return 4*(k//2)+k%2 if part!="check"else k
def chunks(part):return [f"{part}{k}"for k in range(0,SPLITS[part][1],BLOCK)]
def truth(s,m,w,seed,i,move):
    env=init_world(s,seed,i,2);a=controller(s,m,w,geometry=False)
    frames=[];cmd=[];estimate=[];caps=[]
    try:
        for k in range(64):
            y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            u,f,sig,cap=a.step(k,y)
            if k==24 and abs(move).max()>1.e-10:cap=apply_now(a,u,move,y)
            cmd.append(u);estimate.append(sig);caps.append(cap)
            frames.append(env.advance(k,u))
    finally:env.reset_parameters()
    cmd=np.stack(cmd);v=np.vstack(frames);ref=a.ref
    hist=measured(v,ref["request"],cmd)
    y=evaluate_contact(ref,(v,np.array(estimate),np.r_[False,caps[:-1]],np.zeros(64),cmd))
    np.testing.assert_allclose(hist[:,30:43].max(0),y[np.r_[4,28:40]],atol=1.e-9)
    np.testing.assert_allclose(np.sqrt(hist[:,18:30].mean(0)),y[16:28],atol=1.e-9)
    return cmd,dict(y=y,trace=intervals(hist)[:, :43])
def parent(part,k,m,w):
    seed=SPLITS[part][0];i=index(part,k)
    sample=sw_sample(seed,i)
    d=make(sample,m,w,seed,i)
    data={};out=[];command=d.pop("cmd")
    for move in d["moves"]:
        key=move.tobytes()
        if key not in data:
            u,t=truth(sample,m,w,seed,i,move)
            np.testing.assert_array_equal(command,u[:25])
            if data:np.testing.assert_array_equal(t["trace"][:25],out[0]["trace"][:25])
            data[key]=t
        out.append(data[key])
    plant.robot.cache_clear()
    return d,dict(**pack(out),parent=i,runs=len(data))
def block(part,k,out):
    w=bundles();m=load_control(("fuse",));raw=[];labels=[]
    for j in range(k,k+BLOCK):
        x,y=parent(part,j,m,w);raw.append(x);labels.append(y)
    a=pack(raw);b=pack(labels)
    assert all(np.isfinite(v).all()for v in (*a.values(),*b.values()))
    save(out/"legal.npz",**a);save(out/"truth.npz",**b)
    result(dict(split=part,ids=b["parent"].tolist(),runs=int(b["runs"].sum())))
def close():
    summary={}
    for part,(seed,n)in SPLITS.items():
        r=[json.loads((dep(k)/"result.json").read_text())for k in chunks(part)]
        ids=sum([q["ids"]for q in r],[])
        assert len(set(ids))==len(ids)==n and ids==[index(part,k)for k in range(n)]
        summary[part]=dict(n=n,root=seed,family=np.bincount(np.array(ids)%4,minlength=4).tolist(),
               actual=sum(v["runs"]for v in r),logical=n*len(MENU))
    result(dict(menu=MENU,splits=summary,rank=int(np.linalg.matrix_rank(np.hstack(basis_set())))))
def plan():
    verify_graph("kvrepeat",True)
    jobs={k:Task("mx_lhpool.py",(part,int(k[len(part):])),files=SPACE_FILES)
          for part in SPLITS for k in chunks(part)}
    jobs["summary"]=Task("mx_lhpool.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1]
    if op=="summary":close()
    else:block(op,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
