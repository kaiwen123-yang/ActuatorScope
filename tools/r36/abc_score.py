"""ABC1 aggregate. One row per parent after pairing seeds, stratified bootstrap."""
from common import *
import abc_evaluate as ev, abc_plant as p, abc_info as inf
import sys
COLUMNS="cost live regret live_regret action updated effect_rms nll entropy tracking current shaft saturation changed".split()
CONTROLS=("normal","robust","MAP_normal","mean_normal","MAP_robust","mean_robust")
NAMES=(*CONTROLS,*ev.MODES,"mean_joint","MAP_joint")
PAIRS=[(b,"joint") for b in ("plain","random","reverse","robust","normal","signed","cross","mean_joint","MAP_joint","mean_robust")]
PAIRS+=[("plain","gate"),("gate","signed"),("signed","effect"),("effect","cross"),("MAP_robust","robust"),("mean_robust","robust")]
def draws(n):
    rng=np.random.default_rng(370561)
    w=np.zeros((5000,n),np.float32)
    for k in range(4):
        x=rng.integers(n//4,size=(5000,n//4))*4+k
        np.add.at(w,(np.arange(5000)[:,None],x),1.)
    return w/n
def read(tag):
    with np.load(ev.SCORE/(tag+".npz")) as f:
        check(f['sig']==sha(Path(ev.__file__)),"score code")
        return {k:f[k] for k in f.files if k!='sig'}
def summarize(tag):
    raw=read(tag);n=p.ROOTS[tag][1]
    w=draws(n);spans={};db={}
    for ch in inf.CHANNELS:
        groups={}
        for mode in NAMES:
            keys=[ch+"_"+mode+("" if mode in CONTROLS else "_"+str(s)) for s in SEEDS]
            a=np.stack([raw[k] for k in keys])
            check(a.shape==(3,n,14) and np.isfinite(a).all(),"data")
            check((a[:,:,2:4]>=-1e-7).all(),"oracle")
            check((a[:,:,4]//3==a[:,:,5]//3).all(),"prefix")
            if mode.startswith(('MAP_','mean_')):a[:,:,1]=a[:,:,3]=a[:,:,13]=np.nan
            groups[mode]=a
        db[ch]=groups
    db["balanced"]={k:np.mean([g[k] for g in db.values()],0) for k in NAMES}
    for ch,g in db.items():
        means={m:q.mean(0) for m,q in g.items()}
        tab={}
        for k,q in means.items():
            u=q.mean(0)
            d={name:float(u[j]) for j,name in enumerate(COLUMNS) if j not in (4,5) and np.isfinite(u[j])}
            d["worst5_regret"]=float(np.sort(q[:,2])[-int(np.ceil(n*.05)):].mean())
            d["per_seed"]=g[k][:,:,2].mean(1).tolist()
            d["family_regret"]=[float(q[i::4,2].mean()) for i in range(4)]
            tab[k]=d
        cols=[];labels=[]
        for a,b in PAIRS:
            for idx in [0,1,6]:
                if idx==1 and a.startswith(("MAP_","mean_")):continue
                labels.append(a+"-"+b+"_"+COLUMNS[idx]);cols.append(means[a][:,idx]-means[b][:,idx])
        for k in ('robust','joint','normal','plain'):
            labels.append(k+"_live_gain");cols.append(means[k][:,0]-means[k][:,1])
        deltas=np.stack(cols,1)
        check(np.isfinite(deltas).all(),"paired")
        intervals=np.quantile(w@deltas,[.025,.975],axis=0)
        comparisons={}
        for j,l in enumerate(labels):
            x=deltas[:,j]
            comparisons[l]=dict(gain=float(x.mean()),ci=intervals[:,j].tolist(),improved=int((x>1.e-7).sum()),
                                    hurt=int((x< -1.e-7).sum()),worst=float(x.min()))
        spans[ch]=dict(results=tab,contrasts=comparisons)
        print(tag,ch,"regret",[(k,round(tab[k]['regret'],5)) for k in ('normal','robust','mean_robust','plain','gate','signed','effect','cross','joint','random')],flush=True)
    report("abc_result_"+tag,root=p.ROOTS[tag][0],parents=n,summary=spans,score=sha(Path(__file__)),
           evaluate=sha(Path(ev.__file__)),temperature=json.loads((ev.SCORE/"temperature.json").read_text())["rows"])
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:summarize(tag)
