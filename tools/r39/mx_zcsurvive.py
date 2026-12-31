"""Only the two original ABC plans surviving every one of the first ten futures.
This is a selected diagnostic. Do not add the repetitions to the denominator of systems."""
from mx_zxtrial import *
from mx_zcnoise import ARMS as PREV,name as prior_name
KEYS=((4140031,38),(4140031,53))
TEST=("hold","ABC","wide")
PARTS=range(10,66,8)
def measure_block(r,i,k,out):
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    a=np.load(verify(DIR/"zxtrial"/tag(r,i))/"legal.npz")
    u=a["move"][:,[TAGS.index(z)for z in TEST]]
    assert not a["tap"][:,TAGS.index("ABC")].any()
    trial=[]
    for j in range(k,k+8):
        rows=[]
        for h,w in enumerate(ws):
            for sub in (2,4):
                pairs=[episode(s,m,w[0],r,i,0,wrap(v),rep=j,sub=sub)for v in u[h]]
                for t in pairs[1:]:np.testing.assert_array_equal(t["cmd"][:30],pairs[0]["cmd"][:30])
                rows.append([t["y"]for t in pairs])
        trial.append(rows)
    assert np.isfinite(trial).all();np.savez(out/"scores.npz",y=trial)
    result(dict(root=r,i=i,k=k,calls=8*6*len(TEST)))
def finish(out):
    rows=[]
    for r,i in KEYS:
        old=np.load(verify(DIR/"zcnoise"/prior_name(r,i,2))/"scores.npz")["y"]
        old=old[:,:,[PREV.index(k)for k in TEST]]
        held=np.concatenate([np.load(dep(prior_name(r,i,j))/"scores.npz")["y"]for j in PARTS])
        y=np.concatenate([old,held]);s=joint_contact(y,y[:,:,:1]);assert len(y)==64
        assert s["joint"][:8,:,1].all()
        for j,t in enumerate(TEST[1:],1):
            g=y[:,:,0,1]-y[:,:,j,1];ok=s["joint"][:,:,j].all(1)
            rows.append(dict(root=r,i=i,method=t,old8=int(ok[:8].sum()),new56=int(ok[8:].sum()),all64=int(ok.sum()),
              large64=int((ok&(g>.01).all(1)).sum()),over5=int(s["over5"][:,:,j].any(1).sum()),
              min_N=g.min(),mean_N=g.mean()))
    export(out/"retention.csv",rows)
    result(dict(added=2*56*6*3,parents=2,selected=True))
def plan():
    jobs={};f=XF+("mx_zcnoise.py",DIR/"zcnoise/summary/done.json")
    for r,i in KEYS:
        depfiles=f+(DIR/"zxtrial"/tag(r,i)/"done.json",DIR/"zcnoise"/prior_name(r,i,2)/"done.json")
        for j in PARTS:jobs[prior_name(r,i,j)]=Task("mx_zcsurvive.py",(r,i,j),files=depfiles)
    jobs["summary"]=Task("mx_zcsurvive.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":finish(out)
    else:measure_block(*map(int,sys.argv[1:]),out)
