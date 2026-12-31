"""Verify all 7 reversal levels for the same first four commands. No real sensor streams."""
from mx_yeprep import ROOTS,COUNT,STEP,which,S,Task,DIR,dep,result,time,Path,os,sys,np,json,verify,pieces
from ws7_grid import F,priority,boundary,mesh,INDEX,PRE,GRID,torch,triple,cuda
from jx_state import setup
from qx_stats import export
MF=tuple(dict.fromkeys(S+F+("mx_yemask.py","ws7_grid.py","mx_ws7mask.py","mx_wwissue.py",DIR/"yeprep/summary/done.json")))
def source(r,j,h):
    return dict(np.load(verify(DIR/"yeprep"/which(r,j))/(which(r,h)+".npz")))
def alternative(d,k):
    m=d["pre"]//7*7+k
    np.testing.assert_array_equal(PRE[m,:4],PRE[d["pre"],:4])
    np.testing.assert_array_equal(PRE[m,4],np.full(len(m),-1.5+.5*k))
    return dict(d,pre=m)
def grid(d,w,steps,history=True):
    allx=[];values=[]
    for k in range(7):
        h,c=triple(d["params"],PRE[alternative(d,k)["pre"]],w,steps)
        allx.append(h);values.append(c)
    H=torch.stack(allx,2).flatten(2,3)
    V=torch.stack(values,2).flatten(2,3)
    assert torch.equal(H[:,:,:,:,:8],H[:,:,:1,:1,:8].expand_as(H[:,:,:,:,:8]))
    assert torch.equal(H[:,:,:,:,:14],H[:,:,:,:1,:14].expand_as(H[:,:,:,:,:14]))
    assert torch.equal(H.unflatten(2,(7,7))[...,:10],H.unflatten(2,(7,7))[:,:,:,:1,:,:10].expand_as(H.unflatten(2,(7,7))[...,:10]))
    return H,V
def admissible(d):
    cap=priority(d["params"],d["old"])
    masks=[];gap=0.;keep=[];calls=0
    for z in range(7):
        a=alternative(d,z)
        m,g=boundary(a,GRID,40,cap,True)
        u,v=boundary(a,GRID,80,cap,True)
        m&=u;gap=max(gap,g,v);sizes=[int(m.sum())]
        tests=2*len(GRID)
        for q in mesh():
            for k in range(0,len(q),128):
                b=q[k:k+128]
                m&=boundary(a,b,80,cap)[0];tests+=len(b)
            sizes.append(int(m.sum()))
        masks.append(m);keep.append(sizes);calls+=tests*len(cap)*343
    U=torch.stack(masks,1).cpu().numpy()
    n=len(cap);I=np.arange(n)
    earlier=U[I,d["pre"]%7]
    a=np.arange(7)
    small=earlier[:,a,a].reshape(n,49)[:,np.argsort(INDEX.ravel())]
    np.testing.assert_array_equal(small,d["valid"])
    assert U.reshape(n,-1).any(1).all()
    return U.reshape(n,49,49),np.sum(keep,0),calls,gap,earlier.sum((1,2,3))
def run(r,j,out):
    setup(66100);now=time.perf_counter()
    counts=[];calls=0;gap=0.;prior=0;more=0;many=0
    for h in range(j,j+4*STEP,STEP):
        d=source(r,j,h)
        m,b,c,e,p=admissible(d)
        counts.append(b);calls+=c;gap=max(gap,e);prior+=int(p.sum())
        more+=int((m.sum((1,2))>p).sum())
        many+=int((m.reshape(STEP,7,-1).any(2).sum(1)>1).sum())
        np.savez(out/(which(r,h)+".npz"),mask=m)
    result(dict(root=r,j=j,n=4*STEP,calls=calls,gap=gap,prior=prior,more=more,multiple=many,
              retained=np.sum(counts,0).tolist(),seconds=time.perf_counter()-now,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={which(r,j):Task("mx_yemask.py",(r,j),files=MF+(DIR/"yeprep"/which(r,j)/"done.json",),gpu=7300)for r,j in pieces()}
    q["summary"]=Task("mx_yemask.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        export(out/"admissible.csv",[dict(root=b["root"],j=b["j"],n=b["n"],previous=b["prior"],unlocked=b["retained"][-1],
              extra=b["more"],multiple=b["multiple"],calls=b["calls"],gap=b["gap"])for b in a])
        result(dict(**{k:sum(v[k]for v in a)for k in ("n","calls","prior","more","multiple")},gap=max(v["gap"]for v in a),
                    retained=np.sum([v["retained"]for v in a],0).tolist()))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
