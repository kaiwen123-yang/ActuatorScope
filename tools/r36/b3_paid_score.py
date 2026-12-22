"""Decompose the calibrated and task-period costs with every counterfactual using its own measurements."""
from common import *
import b3_paid as pay,b3_judge as judge,b2_valuebase as v,b2_plant as b,abc_score as bs
import sys
def panel(tag,model):
    rows=[]
    for i in range(0,b.SPLITS[tag][1],32):
        with np.load(pay.path(tag,i,model)) as f:
            np.testing.assert_array_equal(f["sig"],pay.sig(tag,i,model))
            rows.append({k:f[k]for k in ("truth","fine","base","moves","held","picked")})
    cols={k:np.concatenate([x[k]for x in rows])for k in rows[0]}
    def view(i):
        a=cols["moves"][:,i]
        return (cols["truth"][:,i],cols["fine"][:,i],a,(a!=cols["base"][:,i]).sum(1))
    by={k:view(i)for i,k in enumerate(pay.active.NAMES)}
    return by,cols["held"],cols["picked"]
def decompose(y,base,fixed,plan):
    n=len(y)//6
    direct=(fixed-base)[:,v.IDX].reshape(n,6,9)
    after=(y-fixed)[:,v.IDX].reshape(n,6,9)
    np.testing.assert_allclose(direct[:,:5,:5],0.,atol=1.e-7)
    np.testing.assert_allclose(y[plan==0],base[plan==0],rtol=1.e-8,atol=1.e-7)
    net=(y-base)[:,v.IDX].reshape(n,6,9)
    np.testing.assert_allclose(direct+after,net,atol=1.e-10)
    def stat(x):
        return dict(average=x.mean((0,1)).tolist(),by_case=x.mean(0).tolist(),
                    higher=int((x[:,:,1:]>1.e-10).any(2).sum()),improved=int((x[:,:,0]<-1.e-7).sum()))
    return dict(active=int((plan!=0).sum()),direct=stat(direct),reaction=stat(after),combined=stat(net))
def report_model(tag,model):
    n=b.SPLITS[tag][1]
    w=bs.draws(n).astype(float)
    menus,held,picks=panel(tag,model)
    base=menus["passive"]
    methods={k:judge.describe(x)for k,x in menus.items()}
    values={};pairs={}
    for i,k in enumerate(pay.active.NAMES):
        if i==0:continue
        x=menus[k]
        values[k]=decompose(x[0],base[0],held[:,i],picks[:,i])
        test=judge.compare(base,x,w)
        pairs[k+"_vs_passive"]=test
        y=test["contrast"]
        print(tag,model,k,np.round([y["gain"][0],y["lo"][0],y["hi"][0]],5),test['episodes'],y["trade"],
               test["individual_higher"],y["groups_meeting_direction"],test["simultaneous"]["supported"],flush=True)
        if k!="action":
            pairs["action_vs_"+k]=judge.compare(x,menus["action"],w)
    report("b3_paid_"+tag+"_"+model,parents=n,root=b.SPLITS[tag][0],estimator=model,methods=methods,
           decomposition=values,pairs=pairs,code=[*pay.src(),sha(Path(judge.__file__)),sha(Path(__file__))])
def incentives(tag):
    n=b.SPLITS[tag][1]
    w=bs.draws(n).astype(float)
    arms={model:panel(tag,model)[0]for model in ("avg","joint","point","profile")}
    pairs={};interactions={}
    for k in pay.active.NAMES:
        for base in ("point","avg","profile"):
            test=judge.compare(arms[base][k],arms["joint"][k],w)
            pairs[f"{k}_joint_vs_{base}"]=test
            def benefit(model,a):
                return (arms[model]["passive"][0]-arms[model][a][0])[:,v.IDX]
            # Difference-in-differences. Inference changes are measured with the *same* active intervention.
            diff=benefit("joint",k)-benefit(base,k)
            val=diff.reshape(n,6,9)
            interval=np.quantile(w@val.mean(1),[.025,.975],axis=0)
            interactions[f"{k}_joint_vs_{base}"]=dict(mean=val.mean((0,1)).tolist(),
                             lo=interval[0].tolist(),hi=interval[1].tolist(),by_case=val.mean(0).tolist())
    print(tag,"action contrast",interactions["action_joint_vs_avg"]["mean"],flush=True)
    report("b3_paid_mix_"+tag,parents=n,root=b.SPLITS[tag][0],pairs=pairs,did=interactions,code=[*pay.src(),sha(Path(__file__))])
if __name__=="__main__":
    verify()
    tag,model=sys.argv[1:]
    check(tag in ("dev","cal"),"development")
    if model=="mix":incentives(tag)
    else:report_model(tag,model)
