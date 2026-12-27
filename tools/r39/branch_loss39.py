"""Post-hoc candidate-level audit. No new fitting, thresholds, candidates or plant calls."""
from base39 import *
from scipy.stats import t as student
from jobs39 import job,run
from math import comb
import branch_score39 as evaluator
from branch_score39 import d,lab,pred,sim,OPTIONS,PHASE,TEST,TIER,K,u

ROOT=OUT/"choice"
ROOT.mkdir(exist_ok=True)
BASE=OUT/"branch/report"
SUMMARY=BASE/"branch_means.csv"
RECEIPT=OUT/"state/brancheval.report.json"
KEYS=("ideal","lost_burden","lost_gain","lost_order","lost_unsafe","net","raw","adverse",
      "false_accept","harm","chosen","rescued","uncovered","risk_margin")
BILLS=("sample_peak_A","sample_rms_A","sample_peak_Nm","sample_rms_Nm",
       "grid_peak_A","grid_rms_A","grid_peak_Nm","grid_rms_Nm")
COMPARE=("outside","pair","nodiff","static","individual","gru")
POWER=1<<np.arange(8)
CODE=np.arange(256)
WEIGHT=np.empty((256,8))
for i,h in enumerate(POWER):
    WEIGHT[:,i]=[(1 if not j&h else -1)/(8*comb(7,int(j&~int(h)).bit_count())) for j in CODE]
assert abs(WEIGHT.sum(0)).max()<1.e-10


def source():
    return {**evaluator.source(),**signed(__file__)}


def loss_by_bill(worth,reject):
    # Each subset permits candidates that fail none of those bills. The initial
    # entries use each candidate's full set of passed tests. A downward max
    # transform fills all subsets, avoiding an n x 17 x 256 allocation.
    rows=np.arange(len(worth))
    allowed=255-(reject.astype(int)@POWER)
    value=np.zeros((len(worth),256))
    np.maximum.at(value,(rows[:,None],allowed),worth)
    for h in POWER:
        a=value.reshape(len(worth),-1,2,int(h))
        np.maximum(a[:,:,0],a[:,:,1],out=a[:,:,0])
    np.testing.assert_allclose(value[:,0],worth.max(1))
    np.testing.assert_allclose(value[:,-1],np.where(~reject.any(-1),worth,0.).max(1))
    credit=value@WEIGHT
    np.testing.assert_allclose(credit.sum(1),value[:,0]-value[:,-1],atol=2.e-11,rtol=0.)
    assert credit.min()>=-1.e-11
    return credit


def solve(c,bad,permission,tracking):
    gain=c[:,:,0]
    forecast=-tracking[:,:,0]
    safe=~permission.any(-1)
    take=safe&(forecast>.01)
    take[:,0]=True
    where=np.where(take,forecast,0.).argmax(1)
    ix=np.arange(len(c)),where
    cost=bad[ix]
    actual=gain[ix]
    return where,take,np.where(cost,0.,actual),cost,actual


def audit(c,reject,tracking):
    bad=(c[:,:,1:]>sim.EPS).any(-1)
    worth=np.where(bad,0.,c[:,:,0])
    ideal=worth.max(1)
    safe=~reject.any(-1)
    m=np.where(safe,worth,0.).max(1)
    choose,passable,net,cost,gain=solve(c,bad,reject,tracking)
    n=np.where(passable,worth,0.).max(1)
    lost_rank=(n-net)*(~cost)
    lost_unsafe=n*cost
    row=np.arange(len(c))
    # Uncovered counts an actual failure in the whole-interval channels
    # with all sample and grid tests passing. No other failure is excused.
    true_delta=c[row,choose,1:]
    other=np.concatenate([true_delta[:,:4],true_delta[:,8:]],axis=1)
    uncovered=cost&~(other>sim.EPS).any(1)
    assert (choose[cost]!=0).all() and net[cost].sum()==0.
    ledger=np.stack([ideal,ideal-m,m-n,lost_rank,lost_unsafe,net,gain,cost,
              (cost&(n>0)),gain< -sim.EPS,choose!=0,(n>0)&(net>0),uncovered,true_delta.max(1)],1)
    np.testing.assert_allclose(ledger[:,1:6].sum(1),ideal,atol=2.e-12)
    assert ledger[:,1:5].min()>=-1.e-11
    bills=loss_by_bill(worth,reject)
    return choose,passable,ledger,bills


def experiment(tag):
    label=lab.fetch(tag)
    material=d.get(tag,True)
    positive=material["extra"]>0.
    assert positive.sum()==448
    ids=u.assign(tag)-6101
    np.testing.assert_array_equal(ids[::2],ids[1::2])
    mask=np.repeat(positive,2)
    n=mask.sum()
    forecasts=[]
    saved=[]
    permit=[]
    for m in OPTIONS:
        pack=[pred.fetch(tag,m,s)for s in SEEDS]
        def take(key):
            x=np.stack([q[key] for q in pack],axis=2)[:,mask]
            return x[:,np.arange(n),ids[mask]]
        scores=take("expected")
        forecasts.append(scores-scores[:,:,:1])
        saved.append(take("picked"))
        permit.append(take("eligible"))
    del pack
    results=[]
    swaps=[]
    charges=[]
    for i,when in enumerate(PHASE):
        c=sim.effects(label["cost"][i,mask])
        bad=(c[:,:,1:]>sim.EPS).any(-1)
        rec=[]
        bills=[]
        grouped=[]
        for j,m in enumerate(OPTIONS):
            f=forecasts[j][i]
            rej=f[:,:,1:]>sim.EPS
            chosen,ok,metrics,units=audit(c,rej,f)
            np.testing.assert_array_equal(chosen,saved[j][i])
            np.testing.assert_array_equal(ok,permit[j][i])
            np.testing.assert_allclose(evaluator.summarize(metrics[:,0]),label["upper"][i,positive])
            rec.append(evaluator.summarize(metrics))
            bills.append(evaluator.summarize(units))
            cross=[]
            for z,other in enumerate(OPTIONS):
                idx,_,net,alert,gain=solve(c,bad,rej,forecasts[z][i])
                eq=label["equal"][i,positive]
                np.testing.assert_array_equal(idx[::2][eq],idx[1::2][eq])
                cross.append(np.stack([evaluator.summarize(net),evaluator.event(alert),
                        evaluator.summarize(gain),evaluator.event(gain< -sim.EPS),
                        evaluator.event(idx!=chosen)],1))
            grouped.append(np.stack(cross))
        results.append(np.stack(rec))
        swaps.append(np.stack(grouped))
        charges.append(np.stack(bills))
    return dict(split=np.stack(results),swap=np.stack(swaps),credit=np.stack(charges))


def files(tag):
    return ROOT/(tag+".npz"),ROOT/(tag+".json")


def stage(tag):
    x=experiment(tag)
    f,r=files(tag)
    save(f,**x)
    write(r,dict(prior=sha(RECEIPT),tag=tag,source=source(),data=sha(f)))
    print(tag,x["split"].shape,x["swap"].shape,flush=True)


def summary():
    prior=table(SUMMARY)
    data={}
    for tag in TEST:
        f,r=files(tag)
        assert read(r)==dict(prior=sha(RECEIPT),tag=tag,source=source(),data=sha(f))
        data[tag]=load(f)
    totals=[]
    ledger=[]
    cross=[]
    pairs=[]
    sources=[]
    largest=0.
    for tier in ("original","mixed"):
        keys=[t for t in TEST if TIER[t]==tier]
        for i,when in enumerate(PHASE):
            def pack(key):
                return np.stack([data[t][key][i]for t in keys])
            c=pack("split")
            b=pack("credit")
            z=pack("swap")
            assert z.shape==(4,15,15,448,5)
            for j,m in enumerate(OPTIONS):
                v=dict(tier=tier,cut=when,model=m,parents=1792)
                r=dict(zip(KEYS,c[:,j].mean((0,1)),strict=True))
                totals.append(dict(**v,**r))
                ledger.append(dict(**v,**dict(zip(BILLS,b[:,j].mean((0,1)),strict=True))))
                row=next(r for r in prior if (r["tier"],r["model"],r["cut"],r["subset"])==(tier,m,when,"positive"))
                err=max(abs(r["net"]-float(row["qualified_mrad"])),
                        abs(r["lost_burden"]+r["lost_gain"]-float(row["denied_mrad"])),
                        abs(r["raw"]-float(row["gain_mrad"])),
                        abs(z[:,j,j,:,1].mean()-float(row["bad"])),
                        abs(z[:,j,j,:,3].mean()-float(row["harm"])))
                largest=max(largest,err)
                for pos,t in enumerate(keys):
                    sources.append(dict(**v,program=K[t],within=448,**dict(zip(KEYS,c[pos,j].mean(0),strict=True))))
                for k,other in enumerate(OPTIONS):
                    avg=z[:,j,k].mean((0,1))
                    cross.append(dict(**v,ranking=other,**dict(zip(("qualified_mrad","event","gain_mrad",
                       "harm","changed_choice"),avg,strict=True))))
            for other in COMPARE:
                a=OPTIONS.index("inside")
                x=OPTIONS.index(other)
                ii=z[:,a,a]
                xx=z[:,x,x]
                ix=z[:,a,x]
                xi=z[:,x,a]
                # Symmetric two-factor replacement. Include the gain threshold
                # with ranking, as both use the predicted tracking objective.
                admission=.5*(ii-xi+ix-xx)
                ordering=.5*(ii-ix+xi-xx)
                total=ii-xx
                np.testing.assert_allclose(admission+ordering,total,atol=2.e-12)
                for treatment,out in (("admission",admission),("ranking",ordering),("full",total)):
                    for q,field in enumerate(("qualified_mrad","event","gain_mrad","harm")):
                        xarr=out[:,:,q]
                        stat=evaluator.stats(list(xarr),2*3*len(COMPARE)*3*4)
                        pairs.append(dict(tier=tier,cut=when,other=other,treatment=treatment,measure=field,**stat))
    assert largest<2.e-10,largest
    assert len(pairs)==432 and len(cross)==1350
    for f,rows in (("totals",totals),("bills",ledger),("swaps",cross),("terms",pairs),("programs",sources)):
        export(ROOT/f"choice_{f}.csv",rows)
    write(ROOT/"choice_check.json",dict(source=source(),old=sha(SUMMARY),new=sha(RECEIPT),
         agrees=largest,comparisons=len(pairs),swaps=len(cross),denominators=[448]*4,
         scores={k:sha(files(k)[1])for k in TEST}))
    print("largest",largest,flush=True)


def test():
    n=16
    rng=np.random.default_rng(1938744)
    c=rng.normal(size=(n,17,13))
    c[:,:,1:]-=2.
    c[:,0]=0.
    f=rng.normal(size=(n,17,9))
    f[:,:,1:]-=1.
    f[:,0]=0.
    reject=f[:,:,1:]>sim.EPS
    _,_,matrix,b=audit(c,reject,f)
    # Brute force all 256 masks without relying on the maximum transform.
    worth=np.where((c[:,:,1:]>sim.EPS).any(-1),0.,c[:,:,0])
    scores=[]
    for p in range(256):
        denied=reject[:,:,(p&POWER)>0].any(-1)
        scores.append(np.where(denied,0.,worth).max(1))
    val=np.stack(scores,1)
    independent=[]
    for h in POWER:
        z=np.flatnonzero((CODE&h)==0)
        a=np.array([1./(8*comb(7,int(q).bit_count())) for q in z])
        independent.append((val[:,z]-val[:,z+h])@a)
    np.testing.assert_allclose(b,np.stack(independent,1),atol=2.e-10)
    np.testing.assert_allclose(b.sum(-1),matrix[:,1],atol=2.e-10)
    print("all subsets passed",flush=True)


def graph():
    deps=[Path(evaluator.__file__),Path(lab.__file__),Path(pred.__file__),Path(d.__file__)]
    for k in TEST:
        yield job(k,["branch_loss39.py",k],files(k),sources=deps,inputs=[RECEIPT,pred.LOCK,lab.files(k)[1]])
    yield job("summary",["branch_loss39.py","summary"],[ROOT/f"choice_{m}.csv"for m in
              ("totals","bills","swaps","terms","programs")]+[ROOT/"choice_check.json"],deps=TEST,
              sources=deps,inputs=[SUMMARY])


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="test":
        test()
    elif cmd=="summary":
        summary()
    elif cmd=="queue":
        run("choice",graph(),dict(cpu=4,gpu=1),check="--check"in sys.argv)
    else:
        stage(cmd)
