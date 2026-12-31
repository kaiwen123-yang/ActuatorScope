"""Re-evaluate the two 416 large witnesses across unselected measurement realizations.
Use the locked action of the same initialization at each possible start time."""
from mx_zgwait import *
from mx_zftransfer import EXTRA
EXAMPLES=((4160031,36),(4160032,34))
MORE=("wide","reduced","J5_65","shrink","unscaled","nocross","gru")
NEW=("repair36","repair_full")
TEST=(*METHODS,*MORE,*NEW)
START=tuple(range(2,66,8))
def node(r,i,k):return tag(r,i)+"f"+str(k)
def play(r,i,k,out):
    key=tag(r,i)
    modes=np.load(verify(DIR/"zgwait"/key)/"moves.npz")["u"]
    old=np.load(verify(DIR/"zetrial"/key)/"design.npz")["move"]
    new=np.load(verify(DIR/"zftransfer"/key)/"options.npz")
    assert not new["tap"].any()
    z=np.concatenate([old[:,:1],modes,old[:,[ARMS.index(k)for k in MORE]],new["z"][:,[EXTRA.index(k)for k in NEW]]],1)
    assert z.shape==(3,len(TEST),39,6)
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh();total=[];calls=0
    for rep in range(k,k+8):
        block=[]
        for h,w in enumerate(ws):
            for den in (2,4):
                memo={};row=[]
                for u in z[h]:
                    fingerprint=u.tobytes()
                    if fingerprint not in memo:
                        q=episode(s,m,w[0],r,i,0,wrap(u),rep=rep,sub=den)
                        if not memo:prefix=q["cmd"][:25]
                        np.testing.assert_array_equal(prefix,q["cmd"][:25])
                        memo[fingerprint]=q["y"];calls+=1
                    row.append(memo[fingerprint])
                block.append(row)
        total.append(block)
    assert np.isfinite(total).all()
    np.savez(out/"extended.npz",y=total);result(dict(calls=calls,k=k,r=r,i=i))
def report_hold(out):
    rows=[];channels=[];n=0
    for r,i in EXAMPLES:
        files=[dep(node(r,i,k))for k in START]
        n+=sum(json.loads((p/"result.json").read_text())["calls"]for p in files)
        y=np.concatenate([np.load(p/"extended.npz")["y"]for p in files])
        b=y[:,:,:1];ok=joint_contact(y,b)
        for j,k in enumerate(TEST[1:],1):
            g=b[:,:,0,1]-y[:,:,j,1]
            status=ok["joint"][:,:,j].all(1)
            rows.append(dict(root=r,i=i,method=k,n=64,task=int(ok["task"][:,:,j].all(1).sum()),
                joint=int(status.sum()),large=int((status&(g>.01).all(1)).sum()),
                over5=int(ok["over5"][:,:,j].any(1).sum()),min_N=g.min(),mean_N=g.mean()))
            efforts=y[:,:,j,16:]-b[:,:,0,16:]
            for f in range(24):
                channels.append(dict(root=r,i=i,method=k,metric=("Irms","Trms","Ipeak","Tpeak")[f//6],
                    axis=f%6+1,up=int((efforts[:,:,f]>1.e-7).any(1).sum()),max_change=efforts[:,:,f].max()))
    export(out/"extended.csv",rows);export(out/"channels.csv",channels)
    result(dict(calls=n,parents=2,selected=True,future_count=64,logical=2*64*6*len(TEST)))
def plan():
    jobs={}
    for r,i in EXAMPLES:
        k=tag(r,i)
        f=GF+("mx_zftransfer.py",*(DIR/g/k/"done.json"for g in ("zgwait","zetrial","zftransfer")))
        for j in START:jobs[node(r,i,j)]=Task("mx_zghold.py",(r,i,j),files=f)
    jobs["summary"]=Task("mx_zghold.py",("finish",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="finish":report_hold(out)
    else:play(*map(int,sys.argv[1:]),out)
