"""Accepted finite steps, limited to two previously seen driver families for fitting.
The policy featurizer cannot access scored trajectories, world identifiers or the generation rule."""
from mx_wytrial import SRC,tag,Task,DIR,verify,dep,result,export,np,Path,os,sys,json,sw_sample
from mx_wdtrial import setup,collect,load,predict,inputs,plant,packseq
from mx_wyfit import load as net,predict as estimate
from mx_wykernel import operator
from zv_fast import compute,packet,build
from zs_basis import matrix,IDX
from dx_contactctl import joint_contact
from mx_flow import TOP
SUITES={422:("wdtrial",list(range(4,20))),426:("wjtrial",list(range(3,19))),
        429:("wutrial",list(range(3,19))),432:("wytrial",[*range(3,18),19]),
        435:("wjcontrol",[*range(3,7),*range(8,20)])}
GRIDS=dict(fit=tuple((k*10000+t,i)for k in (422,426,429,432)for t in (31,32)for i in range(72)if i%4<2),
           diag=tuple((4350000+t,i)for t in (31,32)for i in range(72)))
assert len(GRIDS["fit"])==288 and len(GRIDS["diag"])==144
N=6
S=tuple(dict.fromkeys(SRC+("mx_wkdesign.py","mx_wytrial.py","mx_wjcontrol.py","mx_wutrial.py","wj_inverse.py",
     "mx_wjtrial.py","mx_wyfit.py","mx_wykernel.py","mx_wdtrial.py",
     DIR/"wjcontrol/summary/done.json",TOP/"experiments/r39/wk_finite.md")))
def items():return [(k,j)for k,v in GRIDS.items()for j in range(0,len(v),N)]
def slot(k,j):return k+str(j)
def files(r,i):
    g,ids=SUITES[r//10000];q=tag(r,i)
    return DIR/g/q,DIR/g/("x"+q)
def proposals(r,i):
    g,ids=SUITES[r//10000]
    p=verify(files(r,i)[0]);file="sealed"if g=="wjcontrol"else"locked"
    with np.load(p/(file+".npz"))as f:
        z=f["actions"][:,ids];t=f["tap"][:,ids];prefix=f["origin"]
    assert z.shape==(3,16,39,6)and not t.any()and not z[:,:,:5].any()
    u=coeff(z)
    weights=np.zeros((3,len(ids)))
    for h in range(3):
        selected=set()
        for j,v in enumerate(z[h]):
            if abs(v).max()>1.e-9 and v.tobytes()not in selected:
                weights[h,j]=1.;selected.add(v.tobytes())
    return u,weights,prefix
def coeff(z):
    V=matrix()[:,12:]
    x=z.reshape(-1,234)
    h=np.linalg.lstsq(V,x.T,rcond=None)[0].T
    gap=float(abs(h@V.T-x).max())
    assert gap<1.e-8,gap
    return h.reshape(*z.shape[:-2],48)
def true_scores(r,i):
    g,ids=SUITES[r//10000]
    p=verify(files(r,i)[1]);file="actual"if g=="wjcontrol"else"scored"
    y=np.load(p/(file+".npz"))["y"]
    a=y[:,:,ids].transpose(0,2,1,3);b=y[:,:,:1].transpose(0,2,1,3)
    v=joint_contact(a,b);d=a-b
    assert a.shape==(3,16,4,40)
    return dict(d=d[...,IDX],status=np.stack([v[t]for t in ("force","task","joint","over5","burden")],-1),
              held=b[...,IDX])
def feature(ctx,field,nets):
    x=ctx[-1];K=operator(ctx[0][0])
    inp=inputs(x);d=build(x)
    rows=[a[:,12:]for a in x["response"]]
    for model in nets:
        a=estimate(d,K[None,None],model,full=False)
        rows.append(a["G"][0,0,:,12:])
    R=inp["L"][0,0,12:];inv=np.linalg.inv(R)
    error=float(abs(inv@R-np.eye(48)).max());assert error<1.e-8
    fields=predict(inp,field)[0,0]
    assert fields.shape==(24,30,48)
    return dict(sensitivity=np.stack(rows),field=fields,transform=inv,
             initial=x["base"],state=x["aux"],scale=x["scale"])
def commit(r,i,m,ws,n,read,field,nets):
    s=sw_sample(r,i);u,w,cmd=proposals(r,i);a=[]
    for h,v in enumerate(ws):
        agent,d=collect(s,m,v[0],r,i,0)
        np.testing.assert_array_equal(d["cmd"],cmd[h])
        a.append(feature(compute(packet(agent,d,n),read),field,nets))
    plant.robot.cache_clear()
    return dict(command=u,weight=w,**packseq(a))
def run(k,j,out):
    m,ws,n,read,*_=setup()
    field=load("joint");nets=[net(t)for t in ("joint","recurrent","direct")]
    v=[commit(r,i,m,ws,n,read,field,nets)for r,i in GRIDS[k][j:j+N]]
    d=packseq(v);assert all(np.isfinite(q).all()for q in d.values())
    np.savez(out/"inputs.npz",**{key:q.astype("f")for key,q in d.items()})
    # No realized value is passed to commit() or feature().
    t=packseq([true_scores(r,i)for r,i in GRIDS[k][j:j+N]])
    np.savez(out/"truth.npz",**t)
    result(dict(split=k,n=N,start=j,unique=int(d["weight"].sum()),total=int(d["weight"].size)))
def plan():
    q={}
    for k,j in items():
        pins=tuple(p/"done.json"for r,i in GRIDS[k][j:j+N]for p in files(r,i))
        q[slot(k,j)]=Task("mx_wkdesign.py",(k,j),files=S+pins)
    q["summary"]=Task("mx_wkdesign.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(slot(k,j))/"result.json").read_text())for k,j in items()]
        export(out/"groups.csv",v)
        result(dict(n=sum(h["n"]for h in v),unique=sum(h["unique"]for h in v),total=sum(h["total"]for h in v)))
    else:run(sys.argv[1],int(sys.argv[2]),out)
