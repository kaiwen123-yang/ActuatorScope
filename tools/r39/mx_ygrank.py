"""Compare forecasts on exactly the same set of continuously optimized candidates. No scoring labels."""
from mx_ycplan import *
from mx_ycforecast import STRIDE,entry
from mx_ydpredict import STYLES
from zs_read import PEAK
from mx_flow import TOP
from zt_input import plane
GRID=acts(0)
NETS=("joint","direct","recurrent","winner","nocross","wide")
DNET=("event","hard","strong","sparse","physical_rate","no_dose")
F=tuple(dict.fromkeys(Q0+("mx_ygrank.py","mx_ydpredict.py","yd_event.py","mx_ydfit.py","zt_input.py","zs_read.py","mx_ycforecast.py",
      TOP/"experiments/r39/yg_protocol.md",DIR/"ycplan/summary/done.json",DIR/"ydpredict/summary/done.json",
      *(DIR/"ydpredict"/k/"done.json"for k in DNET))))
def dynamic(peaks,J,past,alpha):
    # Return 13 peak cost changes per command. Lead axes are parent, history.
    v=np.concatenate((past[...,None,:],peaks),-2).astype(float)
    rel=v-v.max(-2,keepdims=True)
    p=np.einsum("...tck,...ak->...atc",J.astype(float),alpha,optimize=True)
    return np.maximum((rel[...,None,1:,:]+p).max(-2),rel[...,0:1,:])
def rms(X,K,h,a):
    base=X[...,15:30].astype(float)
    flow=np.einsum("...tck,...ak->...atc",K[...,15:30,:].astype(float),a,optimize=True)
    v=np.maximum(0.,base[...,None,:,:]+flow)
    span=np.r_[64.,26.,64.,26.,np.full(12,64.)]
    def fold(y):
        z=y*y
        t=z.sum(-2);j=z[...,:21,:].sum(-2)
        return np.concatenate((t[...,0:1],j[...,0:1],t[...,1:3].sum(-1,keepdims=True),j[...,1:3].sum(-1,keepdims=True),t[...,3:]),-1)
    orig=fold(base)+plane(h)
    return np.sqrt((fold(v)+plane(h)[...,None,:])/span)-np.sqrt(orig/span)[...,None,:]
def line(g,a):return a@g.swapaxes(-2,-1)
def block_at(net,j):
    with np.load(verify(DIR/"ydpredict"/net)/("angle"+str(j)+".npz"))as f:return dict(f)
def local(k,j):
    f=verify(DIR/"ycforecast"/entry(k,0))
    with np.load(f/(str(j)+".npz"))as p:return dict(p)
def estimate(j):
    sides=POP[j:j+STRIDE]
    with_inputs=packseq([reader(r,i,0,("X","K","DG","h","past"))for r,i in sides])
    a=np.stack([np.load(verify(DIR/"ycplan"/task(r,i,0))/"choice.npz")["alpha"]for r,i in sides])
    x=with_inputs;g=x["DG"]
    assert a.shape==(len(sides),3,len(GRID),48)
    v=dict(physics=line(g[:,:,0],a),physical_worst=line(g,a[:,:,None]).max(2))
    for k in NETS:v["yb_"+k]=line(local(k,j)["G"].astype(float),a)
    for k in DNET:v["yd_"+k]=line(block_at(k,j)["G"].astype(float),a)
    v["mixed"]=np.concatenate((v["yb_joint"][...,:4],v["physics"][...,4:]),-1)
    v["firm"]=np.maximum(v["physics"],v["yd_event"])
    b=local("joint",j)
    for k,l,J in (("physics",x["X"],x["K"]),("yb_joint",b["z"],b["flow"])):
        y=v[k].copy()
        y[...,PEAK]=dynamic(l[...,30:43],J[...,30:43,:],x["past"],a)
        y[...,np.r_[0:4,6:18]]=rms(l,J,x["h"],a)
        v[k+"_finite"]=y
    for k in ("event","hard","strong"):
        d=block_at(k,j)
        y=v["yd_"+k].copy()
        y[...,PEAK]=dynamic(d["z"],d["J"],x["past"],a)
        v["yd_"+k+"_finite"]=y
    for k,q in v.items():
        assert np.isfinite(q).all()and q.shape==(*a.shape[:3],30)
    return v,a
def select(r,policy):
    # Separate each observation's decision. No winner is chosen by aggregating a sibling.
    ok=(r[...,:2].max(-1)<-1.e-7)&(r[...,2:].max(-1)<=1.e-7)
    cost=r[...,1]
    if policy=="task":ok=(r[...,:2].max(-1)<-1.e-7)&(r[...,2:6].max(-1)<=1.e-7)
    if policy=="least":
        # A stress diagnostic. Always pick the smallest forecasted positive violation on the original feasible sets.
        power=np.maximum(r[...,6:],0.).max(-1)
        cost=power+.001*cost
        ok=(r[...,:2].max(-1)<-1.e-7)
    return np.where(ok.any(-1),np.where(ok,cost,np.inf).argmin(-1),-1)
def run(j,out):
    v,a=estimate(j)
    names=list(v)
    keep=np.stack([v[k]for k in names],2)
    choices=np.stack([select(keep,v)for v in ("all","task","least")],-1)
    np.savez(out/"forecast.npz",prediction=keep,choice=choices)
    result(dict(j=j,n=len(a),names=names,available=int((choices[...,0]>=0).sum())))
def keys():return list(range(0,len(POP),STRIDE))
def plan():
    q={}
    for j in keys():
        f=tuple(DIR/k/task(r,i,0)/"done.json"for k in ("ycscene","ycplan")for r,i in POP[j:j+STRIDE])
        q["b"+str(j)]=Task("mx_ygrank.py",(j,),files=F+f)
    q["summary"]=Task("mx_ygrank.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        x=[json.loads((dep("b"+str(k))/"result.json").read_text())for k in keys()]
        assert all(v["names"]==x[0]["names"]for v in x)
        result(dict(n=sum(v["n"]for v in x),methods=x[0]["names"],candidates=GRID,available=sum(v["available"]for v in x)))
    else:run(int(sys.argv[1]),out)
