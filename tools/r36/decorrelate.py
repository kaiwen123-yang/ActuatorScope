"""Coherent current-stream cyclic shift. Preserve within-current temporal structure and all kinematics."""
from common import *
import torch as th
from torch.nn import functional as F
import sys
import pilot, longrun as lr, roll
from evidence import CI
from itertools import product

D=RUN/"dr/d3"
D.mkdir(parents=True,exist_ok=True)
OLD=lr.DEST
ORIG=lr.signature
SOURCE=lr.source
def sig():
    return {**ORIG(),"current_shift":sha(Path(__file__))}
def altered(panel,ids,kind):
    x,u,s,y=[v.clone() for v in panel]
    if kind=="aligned":return x,u,s,y
    for j in ids.unique():
        k=th.nonzero(ids==j).flatten()
        if kind=="rotate":p=k.roll(len(k)//2)
        elif kind=="lag":p=k.roll(1)
        else:raise ValueError(kind)
        x[k,:,:,3:5]=x[p,:,:,3:5]
        u[k,:,2]=u[p,:,2]
        y[k,:,1]=y[p,:,1]
    for v,w in [(x[:,:,:,:3],panel[0][:,:,:,:3]),(x[:,:,:,5:],panel[0][:,:,:,5:]),(y[...,0],panel[-1][...,0])]:
        check(th.equal(v,w),"kinematic corruption")
    check(not th.equal(y[...,1],panel[-1][...,1]),"constant")
    return x,u,s,y

def swapped(variant,seed,arm,small):
    if arm not in ("rotate","lag"):raise ValueError(arm)
    path=D/f"source_{variant}_{seed}_{arm}.pt"
    src=RUN/"models"/f"{variant}_{seed}_root.pt"
    meta=dict(variant=variant,seed=seed,arm=arm,root=sha(src),K=sha(DATA/"K.npz"),S=sha(DATA/"S.npz"),code=sig())
    if not small and path.exists():
        b=th.load(path,map_location="cpu",weights_only=True)
        check(b["meta"]==meta,"changed source")
        return b["state"],meta
    k,_,r=pilot.panel("K")
    data=altered(k,r,arm)
    net=pilot.Shared(variant).cuda()
    base=th.load(src,map_location="cpu",weights_only=True)
    check(set(base["sig"]["sources"])=={"S","P"} and base["sig"]["code"]==sig()["pilot"],"root")
    net.load_state_dict(base["state"])
    pilot.seed_all(seed+100);head=pilot.Head(1).cuda()
    seq=["S" if j%2 else "K" for j in range(2 if small else pilot.ADD)]
    pilot.fit(net,head,{"K":(data,None),"S":(pilot.panel("S")[0],None)},seq,128 if small else pilot.SRC_BATCH,seed+200)
    state=pilot.cpu_state(net)
    if not small:
        tmp=path.with_suffix(".part")
        th.save(dict(meta=meta,state=state),tmp);tmp.replace(path)
    return state,meta

def train(kind,seed,mode,n,small):
    # Only this process uses the alternate input. Old scripts and checkpoints are not modified.
    lr.DEST=D;lr.signature=sig;lr.source=swapped;lr.ARMS={"negative":(mode,)}
    lr.train(kind,seed,"negative",n,small)

def get(kind,s,arm,n):
    cold=arm in ("lag","rotate")
    path=(D if cold else OLD)/f"{kind}_{s}_{arm}_{n}.pt"
    a=th.load(path,map_location="cpu",weights_only=True);g=a["sig"]
    check(g["code"]==(sig() if cold else ORIG()) and g['seed']==s and g["arm"]==arm and g["structure"]==kind,"signature")
    if not cold:
        check(sha(path)==json.loads((OLD/f"manifest_{n}.json").read_text())[path.stem],"published lineage")
    else:
        ck=th.load(D/f"source_{kind}_{s}_{arm}.pt",map_location="cpu",weights_only=True)
        check(ck["meta"]==g["init"],"source")
    return np.asarray(a["values"]),[g["records"],g["targets"],a["cuts"]]

def score(budgets):
    verify();groups={}
    for n in budgets:
        same={};means={};pairs={}
        for kind in ("plain","signed"):
            arr={}
            for arm in ("T5","T6","Ktime","rotate","lag"):
                rows=[]
                for s in SEEDS:
                    y,t=get(kind,s,arm,n)
                    check(same.setdefault(s,t)==t,"paired split")
                    rows.append(y)
                v=np.stack(rows)*[1,1e3,1e3,1e3]
                check(v.shape==(3,4,12,4) and np.isfinite(v).all(),"scores")
                arr[arm]=v[:,-1];means[kind+"_"+arm]=v.mean((0,2)).tolist()
            for a in ("T5","Ktime","rotate","lag"):pairs[kind+"_"+a]=CI(arr[a]-arr["T6"])
        groups[str(n*12)]=dict(means=means,pairs=pairs)
    report("d3" if len(budgets)==4 else "d3pilot",groups=groups,new_models=len(budgets)*12,units=["angle_mrad","current_mA","peak_mA","under_mA"])

if __name__=="__main__":
    if sys.argv[1]=="score":score([1,8,2,4] if len(sys.argv)==2 else [1,8])
    else:train(sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),"smoke" in sys.argv)
