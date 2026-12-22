"""Post-E10 factorial. Reuse or release the initial reliability in Huber-like Cauchy refinements."""
from common import *
import torch as t
import fresh as f, reliability as g, mechanics as m, coupled as c, observer as ob
import sys
ROOT=RUN/"er/factor12"
ROOT.mkdir(parents=True,exist_ok=True)
POLICY=("plain","cross","keep","release","scale","late")
def signature():return np.array([sha(Path(__file__)),*f.stamp().tolist()])
def inputs(p,hist,obs,base,J):
    token,e,_=g.feature(p,hist,obs,base,J)
    return token,e

def infer(loaded,token,J,e):
    net,(mu,sd)=loaded
    x=((token.float()-mu)/sd).clamp(-10,10)
    par,w=zip(*[net(a,j,q,True) for a,j,q in zip(x.split(512),J.float().split(512),e.float().split(512))])
    return t.cat(par).double(),t.cat(w).double()

def step(p,hist,obs,d,w):
    est,J=f.systems(p,hist,d)
    e=(obs-est)/p.new_tensor([.001,.025])
    b=p.new_tensor(ob.BOUND)
    return (d+g.solve(J,e,w/(1+(e/1.5).square()))).clamp(-b,b)

def estimate(a,tag,D,W,policy):
    p,h=a["p"],a["hist"]
    init=D if policy in ("plain","cross") else W[0]
    gates=W[1]
    if policy in ("plain","release"):gates=t.ones_like(gates)
    elif policy=="scale":gates=gates/gates.mean(1,keepdim=True).clamp_min(1.e-6)
    second=step(p,h,a[tag],init,gates)
    last=step(p,h,a[tag],second,t.ones_like(gates) if policy=="late" else gates)
    return second,last

def metric(a,z,target):
    y=m.branch(a["p"],z,a["hist"],a["plan"])[0]
    return m.evaluate(y,a["y"],m.outcome(y,a["plan"][:,0]),target,z,a["latent"]).cpu().numpy()

@t.inference_mode()
def run(tag):
    c.setup(3601);sig=signature()
    a=f.load(tag)
    models={(i,s):f.load_net(i,s,sig[2:].tolist()) for i in ("ordinary","weighted") for s in SEEDS}
    truth=m.outcome(a["y"],a["plan"][:,0])
    for mode in f.TAGS:
        dest=ROOT/(tag+"_"+mode+".npz")
        if dest.exists():
            check(np.array_equal(np.load(dest)["sig"],sig),"cache")
            continue
        base=np.load(f.ROOT/f"rows_{tag}_{mode}.npz")
        check(np.array_equal(base["sig"],sig[1:]),"E10")
        token,e=inputs(a["p"],a["hist"],a[mode],a["base"],a["J"])
        vals={};gaps=[]
        for i,s in enumerate(SEEDS):
            d,_=infer(models["ordinary",s],token,a["J"],e)
            weighted=infer(models["weighted",s],token,a["J"],e)
            for key in POLICY:
                for j,z in enumerate(estimate(a,mode,d,weighted,key),2):
                    scores=metric(a,z,truth)
                    vals.setdefault(key+str(j),[]).append(scores)
                    if j==3 and key in ("plain","keep"):
                        ref=base["ordinary3" if key=="plain" else "weighted3"][i]
                        gaps.append(float(np.abs(scores-ref).max()))
                        np.testing.assert_allclose(scores,ref,atol=1e-7,rtol=1e-7)
        np.testing.assert_array_equal(vals["keep2"],vals["late2"])
        save(dest,**{k:np.stack(v) for k,v in vals.items()},sig=sig,maxgap=np.array(max(gaps)))
        print(tag,mode,"maxgap",max(gaps),flush=True)

def score():
    sig=signature();groups={}
    for tag in f.PAIRS:
        for mode in f.TAGS:
            k=tag+"_"+mode
            with np.load(ROOT/(k+".npz")) as a:
                check(np.array_equal(a["sig"],sig),"lineage")
                v={z:a[z] for z in a.files if z not in ("sig","maxgap")}
                gap=float(a["maxgap"])
            check(len(v)==12 and all(u.shape==(3,4096,13) and np.isfinite(u).all() for u in v.values()),"matrix")
            pairs={i+"_over_"+j:c.compare(v[i],v[j]) for i,j in (
                ("release3","keep3"),("release3","plain3"),("scale3","keep3"),("late3","keep3"),
                ("cross3","plain3"),("keep3","cross3"),("release2","keep2"),("release2","plain2"))}
            groups[k]=dict(table={i:m.summarize(x) for i,x in v.items()},pairs=pairs,gap=gap)
    report("e12",groups=groups,columns=m.COLUMNS,parents=f.N)
if __name__=="__main__":
    verify()
    if sys.argv[1]=="score":score()
    else:run(sys.argv[1])
