"""Aggregate exactly matched H development folds. No tests, no device, no scoring future commands as inputs."""
from common import *
from pilot import BASE,BUDGETS,REV
import torch
from itertools import product

def score(e,r):
    rows=[]
    for k in range(12):
        z=abs(e[r==k])
        rows.append([z[...,0].mean()*1e3,z[...,1].mean(),z[...,1].max()])
    return np.array(rows)

def baseline(train,test,ix):
    x,u,y=[train[k][ix].astype(float) for k in ("x","u","y")]
    def feats(a,b):return np.concatenate([a.reshape(len(a),6,-1),b],-1).reshape(len(a),-1)
    f=feats(x,u);mean=f.mean(0);std=f.std(0).clip(1e-6)
    f=(f-mean)/std;v=(feats(test["x"],test["u"])-mean)/std
    T=y.reshape(len(y),-1);bias=T.mean(0)
    w=np.linalg.solve(f.T@f+.01*len(f)*np.eye(f.shape[1]),f.T@(T-bias))
    return score((v@w+bias).reshape(-1,6,2)-test["y"],test["rec"])

def pair(a,b,rng):
    # Benefit for b, three seeds first averaged in each of the same 12 validation files.
    d=a-b;avg=d.mean(0);rr=avg[rng].mean(1)
    return dict(gain=avg.mean(0).tolist(),lo=np.quantile(rr,.025,axis=0).tolist(),
      hi=np.quantile(rr,.975,axis=0).tolist(),win_files=(avg>0).sum(0).tolist(),
      seed_gains=d.mean(1).tolist())

def main():
    verify()
    state=json.loads((RUN/"state/train.done").read_text())
    check(not state["failed"],"training failed")
    test=dict(np.load(DATA/"H_validation.npz"))
    train=dict(np.load(DATA/"H_train.npz"))
    refs=[sha(DATA/(k+".npz")) for k in ("H_train","H_validation","families_train")]
    check(test['x'].shape==(5946,6,12,7),"H validation shape")
    fam=np.load(DATA/"families_train.npz")["family"]
    checks={s:set() for s in SEEDS}
    rng=np.random.default_rng(362112).integers(0,12,(10000,12))
    count=0;panels={}
    for n in BUDGETS:
        by={};subset={};ns=[]
        for kind,arm in product(("plain","signed"),BASE):
            values=[]
            for s in SEEDS:
                f=RUN/"models"/f"H_{kind}_{s}_{arm}_{n}.pt"
                b=torch.load(f,map_location="cpu",weights_only=True)
                g=b["sig"];ids=g["ids"];sel=np.isin(train["rec"],ids)
                check(g['target']==refs and g['rev']==REV and g['code']==sha(Path(__file__).with_name("pilot.py")),"checkpoint version")
                check((g["seed"],g["arm"],g["variant"],g["n"])==(s,arm,kind,n),"identity")
                check(("K" in g["sources"])==(arm in ("T2","T3","T6","T7")),"K lineage")
                check(np.all(np.bincount(fam[ids])==n) and b["windows"]==int(sel.sum()),"H balance")
                if s not in subset:
                    check(checks[s]<=set(ids),"non-nested");checks[s]=set(ids)
                    subset[s]=ids;ns.append(int(sel.sum()))
                check(subset[s]==ids,"different H fold")
                values.append(b['scores']);count+=1
            by[kind+"_"+arm]=np.array(values)
        by["ridge"]=np.stack([baseline(train,test,np.isin(train["rec"],subset[s])) for s in SEEDS])
        means={k:v.mean((0,1)).tolist() for k,v in by.items()}
        pairs={}
        for kind in ("plain","signed"):
            for a,b in (("T5","T6"),("T5-X","T6"),("T1-F","T2"),("T1","T3"),("T7-K","T7")):
                pairs[kind+":"+a+"->"+b]=pair(by[kind+'_'+a],by[kind+'_'+b],rng)
        pairs["extra_K_benefit_signed"]=pair(by["signed_T5"]-by["signed_T6"],by["plain_T5"]-by["plain_T6"],rng)
        for arm in ("T5","T6","T7"):
            pairs["plain->signed:"+arm]=pair(by["plain_"+arm],by["signed_"+arm],rng)
        for z in by.values():check(z.shape==(3,12,3) and np.isfinite(z).all(),"incomplete")
        save(DATA/f"paired_{n}.npz",**by)
        panels[str(n*12)]=dict(windows=ns,means=means,pairs=pairs)
    check(count==240,"run count")
    target=test["y"];hold=target.copy();hold[...,0]+=test["u"][...,0]
    report("pilot",models=count,train_records=96,validation_records=12,steps=5946,
        columns=["angle_mae_mrad","sdk_current_mae_A","max_abs_current_error_A"],
        baselines=dict(goal=score(target,test["rec"]).mean(0).tolist(),
          hold=score(hold,test["rec"]).mean(0).tolist()),groups=panels)
    for n,z in panels.items():
        print(n,{k:np.round(z["means"][k],6).tolist() for k in ("plain_T5","plain_T6","signed_T5","signed_T6","ridge")})
if __name__=="__main__":main()
