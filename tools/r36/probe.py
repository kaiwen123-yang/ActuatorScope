"""Out-of-family linear probes on frozen source trunks, with and without the recorded reference."""
from common import *
import torch as t
import longrun as lr
import pilot,roll
from evidence import CI
import sys
ROOT=RUN/"dr/d9"
ROOT.mkdir(exist_ok=True,parents=True)
ARMS=("random","T5","T6","Ktime","rotate","lag")
D=16
def frozen(kind,seed,arm):
    pilot.seed_all(seed)
    z=pilot.Shared(kind).cuda()
    if arm in ("rotate","lag"):
        f=RUN/"dr/d3"/f"source_{kind}_{seed}_{arm}.pt"
        pkt=t.load(f,map_location="cpu",weights_only=True)
        sig=pkt["meta"]
        check(sig["K"]==sha(DATA/"K.npz") and sig["variant"]==kind and sig["seed"]==seed,"source")
        z.load_state_dict(pkt["state"])
    elif arm!="random":
        weights,_=lr.source(kind,seed,arm,False)
        z.load_state_dict(weights)
    z.requires_grad_(False)
    return z.eval()

def segments(train):
    root=DATA/"h/dev108/train"
    offset=0;idx=[]
    for f in sorted(root.glob("*/command.npz")):
        with np.load(f) as a:
            _,_,_,u=windows(a["t_ns"]*1e-9,a["q_rad"],a["current_A_sdk"],a["goal_rad"],
                    a["valid"],a["segment"],.075,a["submitted_ns"]*1e-9,.05)
        i=0
        while i+D<=len(u):
            if u[i+D-1]-u[i]==D-1:idx.append(offset+i);i+=D
            else:i+=1
        offset+=len(u)
    check(offset==len(train[3]),"train source")
    return t.tensor(idx,device="cuda")[:,None]+t.arange(D,device="cuda")
def stream(batch,ix):
    x,du,y=lr.label(batch,ix)
    return x,batch[1][ix[:,0]],du.reshape(len(x),-1),y[...,1].abs().amax(1)

def features(matrix,train):
    mu=matrix[train].mean(0)
    sd=matrix[train].std(0).clamp_min(1e-6)
    return ((matrix-mu)/sd).double()
def ridge(z,y,train):
    a=z[train];b=y[train];mu=b.mean(0)
    m=a.T@a
    m.diagonal().add_(len(a)*.01)
    pred=z[~train]@t.linalg.solve(m,a.T@(b-mu))+mu
    return pred.clamp_min(0)
def metrics(pred,v):
    err=(pred-v).abs()
    all_peak=(pred.amax(1)-v.amax(1)).abs()
    rem=[0,1,3,4,5]
    less=(pred[:,rem].amax(1)-v[:,rem].amax(1)).abs()
    return t.stack([err.mean(),all_peak.mean(),less.mean(),*err.mean(0)]).cpu().numpy()*1000
def code():
    return np.array(sha(Path(__file__)))

@t.inference_mode()
def run(seed):
    verify();t.set_num_threads(1);t.cuda.set_per_process_memory_fraction(.20)
    train=pilot.sample("H_train");val=pilot.sample("H_validation")
    tf=t.tensor(np.load(DATA/"families_train.npz")["family"],device="cuda")
    vf=t.tensor(np.load(DATA/"families_validation.npz")["family"],device="cuda")
    check(len(set(vf.tolist()))==12 and len(tf)==96,"folds")
    tr=segments(train);va=t.tensor(roll.select(),device="cuda")
    models={m+"_"+arm:frozen(m,seed,arm) for m in ("plain","signed") for arm in ARMS}
    out={};counts=[]
    for label in range(12):
        fit=t.nonzero(tf[train[-1]]!=label).flatten()
        check(len(t.unique(train[-1][fit]))==88,"excluded family")
        sub=tr[tf[train[-1][tr[:,0]]]!=label]
        hold=va[vf[val[-1][va[:,0]]]==label]
        check(len(hold)>0 and (tf[train[-1][sub]]!=label).all().item(),"held labels")
        x,u,d,y=[t.cat([a,b]) for a,b in zip(stream(train,sub),stream(val,hold))]
        y=y.double()
        keep=t.arange(len(y),device="cuda")<len(sub)
        sx,su,_=pilot.scales(train,fit)
        X=(x/sx[:,None]).clamp(-12,12);U=(u/su).clamp(-12,12)
        sig=pilot.odds(x)[0]
        reps={"raw":None}
        for name,net in models.items():
            reps[name]=t.cat([net(X[j:j+512],U[j:j+512],sig[j:j+512]) for j in range(0,len(y),512)]).flatten(1)
        for task in ("at_cut","replay"):
            # The current submitted change is known in both cases. Future targets are retrospective only.
            raw=features(t.cat([x.flatten(1),d if task=="replay" else d[:,:6]],1),keep)
            for name,v in reps.items():
                z=raw if v is None else t.cat([raw,features(v,keep)],1)
                pred=ridge(z,y,keep)
                out.setdefault(task+"_"+name,[]).append(metrics(pred,y[~keep]))
        counts.append([len(sub),len(hold)])
        print("fold",seed,label,counts[-1],flush=True)
    save(ROOT/f"{seed}.npz",sig=code(),counts=np.array(counts),**{k:np.stack(v) for k,v in out.items()})

def score():
    files=[np.load(ROOT/f"{s}.npz") for s in SEEDS]
    check(all(f["sig"].item()==code().item() for f in files),"version")
    counts=files[0]["counts"]
    check(counts[:,1].sum()==367,"denominator")
    results={}
    for task in ("at_cut","replay"):
        data={k[len(task)+1:]:np.stack([f[k] for f in files]) for k in files[0].files if k.startswith(task+"_")}
        check(all(x.shape==(3,12,9) and np.isfinite(x).all() for x in data.values()),"probe size")
        p={}
        for m in ("plain","signed"):
            for a in ("raw",*[m+"_"+r for r in ("random","T5","Ktime","rotate","lag")]):
                p[a+"_minus_"+m+"_T6"]=CI(data[a]-data[m+"_T6"])
        p["signed_over_plain"]=CI(data["plain_T6"]-data["signed_T6"])
        results[task]=dict(means={k:v.mean((0,1)).tolist() for k,v in data.items()},pairs=p)
    report("d9",groups=results,folds=12,training_records=88,train_blocks=counts[:,0].tolist(),val_blocks=counts[:,1].tolist(),
           units="mA",columns=["axis_mean","all","without_J3","J1","J2","J3","J4","J5","J6"])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
