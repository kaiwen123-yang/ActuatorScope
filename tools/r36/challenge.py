"""Forward held-out simulation roots and predeclared posterior truncations. Uses no target measurements."""
from common import *
from synthetic import block as make_block
import worlds as w
import worldfit as fit
from concurrent.futures import ProcessPoolExecutor
import torch as th
import sys

FOLDS={"repeat":("dev",32),"repeat_shift":("shift",32),"extra_shift":("shift",96)}
MODES=["plain","signed","plain_pair","signed_pair","scrambled_pair"]
CUTS=[4,8,16,32,64,128]

def synth(name):
    tag,first=FOLDS[name]
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",12))) as ex:
        files=list(ex.map(make_block,[(tag,j,128) for j in range(first,first+48)]))
    banks=[]
    for f in files:
        with np.load(f) as p:banks.append([p[k] for k in ("x","u","truth")])
    save(DATA/(name+".npz"),**dict(zip(("x","u","truth"),[np.concatenate(r) for r in zip(*banks)])))
    print(name,len(files),"new S development blocks",flush=True)

def matrix(p,values,y,cut):
    if cut!=w.N:
        v,i=p.topk(cut,dim=1)
        p=th.zeros_like(p).scatter_(1,i,v/v.sum(1,keepdim=True))
    pred=fit.infer(p,values)
    a,b=fit.price(pred),fit.price(y)
    ix=th.arange(len(a),device="cuda");j=a.argmin(1);actual=b[ix,j]
    # +/- 20 mrad: this is a finite contrast, not a differentiable controller gradient.
    post=a[:,2]-a[:,1];diff=b[:,2]-b[:,1]
    under=y[ix,j,2]-pred[ix,j,2]
    return th.stack([actual-b.amin(1),actual-b[:,0],(post-diff).abs(),((post*diff)<0).float(),
        (under>.1).float(),under.clamp_min(0),(actual-b[:,0]>1).float(),j.float()],1)

def screen(name):
    verify();th.set_num_threads(1);th.set_float32_matmul_precision("highest")
    th.cuda.set_per_process_memory_fraction(.40)
    w.run(name)
    _,_,stats=fit.load("S")
    (x,p,e,m,v,y),par,_=fit.load(name,stats)
    check(len(x)==6144,"replica size")
    scores=[];signatures=[]
    with th.inference_mode():
        for kind in MODES:
            keep=[]
            for seed in SEEDS:
                src=RUN/"models/physical3"/f"{seed}_{kind}.pt"
                signatures.append(sha(src))
                net=fit.BankNet(kind.replace("_pair","")).cuda()
                net.load_state_dict(th.load(src,weights_only=True,map_location="cpu")["net"])
                net.eval()
                wt=th.cat([net(x[a:a+512],p[a:a+512],e[a:a+512],m[a:a+512],par) for a in range(0,len(x),512)])
                keep.append(th.stack([matrix(wt,v,y,c) for c in CUTS]).cpu().numpy())
            scores.append(np.stack(keep))
    z=np.stack(scores).astype(float)
    check(np.isfinite(z).all(),"invalid scores")
    save(DATA/("challenge_"+name+".npz"),data=z,models=np.array(signatures),code=np.array(sha(Path(__file__))))
    print("scores",name,z.shape,flush=True)

def summary():
    tables={}
    for name in FOLDS:
        f=np.load(DATA/("challenge_"+name+".npz"))
        check(f["code"].item()==sha(Path(__file__)),"version")
        check(f["models"].tolist()==[sha(RUN/"models/physical3"/f"{s}_{m}.pt") for m in MODES for s in SEEDS],"model signature")
        a=f["data"]
        check(a.shape==(5,3,6,6144,8),"size")
        rows={}
        for i,kind in enumerate(MODES):
            rows[kind]={}
            for k,r in enumerate(CUTS):
                u=a[i,:,k];reg=u[:,:,0].mean(0)
                rows[kind][str(r)]=dict(regret=float(reg.mean()),net_gain=float(-u[:,:,1].mean()),
                    effect_mae=float(u[:,:,2].mean()),flip=float(u[:,:,3].mean()),under_rate=float(u[:,:,4].mean()),
                    under_nm=float(u[:,:,5].mean()),harm_rate=float(u[:,:,6].mean()),changed=float((u[:,:,7]!=a[i,:,-1,:,7]).mean()),
                    tail=float(np.sort(reg)[-308:].mean()))
        diff=a[3,:,-1,:,0]-a[2,:,-1,:,0]
        rng=np.random.default_rng(361780)
        boot=np.concatenate([diff.mean(0)[rng.integers(0,6144,(100,6144))].mean(1) for _ in range(100)])
        rows["signed_pair_minus_plain_pair"]=dict(delta=float(diff.mean()),ci=np.quantile(boot,[.025,.975]).tolist(),
                seeds=diff.mean(1).tolist())
        tables[name]=rows
    report("challenge",results=tables,parents=18432,retained=CUTS)
if __name__=="__main__":
    if sys.argv[1]=="score":summary()
    elif sys.argv[1]=="make":synth(sys.argv[2])
    else:screen(sys.argv[1])
