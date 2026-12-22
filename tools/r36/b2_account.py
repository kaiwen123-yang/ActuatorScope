"""Post-hoc intervention attribution. Never tune on the two completed initial replication roots."""
from common import *
import b2_plant as b,b2_data as data,b2_confirm as cf,b2_stable as st,b2_accept as ac,b2_precision as fine
import abc_score as old
import sys

def values(y,ids):return y[np.arange(len(y)),ids]
def regressive(tag):
    q=st.inputs(tag)
    y,point,p,post,envelope,refit,_=q
    true=fine.load(tag)[:,:,st.c.lim.CHANNELS[:9]]
    with np.load(cf.DIR/(tag+"_picks.npz")) as score:
        picks={k:score[k] for k in score}
    check(np.array_equal(picks["physics"],st.revise(post,picks["first"],"dominance")),"reference")
    n=len(y)//6;draw=old.draws(n)
    result={};costs={};curves={}
    for name in ("physics","point","refit","plain","decision","direct","pair","mechanism"):
        a=picks[name];costs[name]=values(y,a)
    for name in ('point','refit'):
        result[name+"_to_physics"]=cf.simultaneous(costs[name],costs["physics"],draw)
    for name in ("plain","decision","direct","pair","mechanism"):
        net0=picks[name+"_early"];physics0=picks["first"]
        P=costs["physics"];N=costs[name]
        PN=values(y,picks[name+"_same"])
        NP=values(y,st.revise(post,net0,"dominance"))
        # Symmetric path accounting: swap both stages in both orders.
        early=.5*((P-NP)+(PN-N))
        late=.5*((P-PN)+(NP-N))
        np.testing.assert_allclose(early+late,P-N,rtol=0,atol=1.e-10)
        def by(k):
            d=k.reshape(n,6,9).mean(1)
            return dict(mean=d.mean(0).tolist(),ci=np.quantile(draw@d[:,0],[.025,.975]).tolist())
        d=(N-P)[:,0]
        c=values(true,picks[name])[:,0]-values(true,picks["physics"])[:,0]
        altered=picks["physics"]!=picks[name]
        first=net0//5!=physics0//5
        changed=net0!=physics0
        both=changed&(picks[name]!=net0)
        winner=d< -1.e-7
        loser=d>1.e-7
        risk=(N[:,1:]>P[:,1:]+1.e-10).any(1)
        individual=np.where(winner,-d,0.).mean()
        adverse=np.where(loser,d,0.).mean()
        a=np.argsort(d)[-5:][::-1]
        bad=[]
        for i in a:
            bad.append(dict(parent=int(i//6),family=b.FAMILY[i%6],baseline=int(picks["physics"][i]),selected=int(picks[name][i]),
                            before=int(physics0[i]),early=int(net0[i]),loss=float(d[i]),loss8=float(c[i]),
                            delta=(N[i]-P[i]).tolist()))
        model=dict(early=by(early),late=by(late),only_late=by(P-PN),only_early=by(P-NP),
            joint=by(P-N),interaction=by((P-N)-(P-PN)-(P-NP)),changed=int(altered.sum()),
            initial_changed=int(changed.sum()),first_changed=int(first.sum()),switch_twice=int(both.sum()),
            better=int(winner.sum()),worse=int(loser.sum()),gain_and_no_rise=int((winner&~risk).sum()),
            worse_and_higher=int((loser&risk).sum()),gain_part=float(individual),loss_part=float(adverse),
            worst=bad,regret8=float(c.mean()),slope_switch=int(((d*c<0)&(abs(d)>1e-6)).sum()))
        result[name]=model
    no_advance=(point[:,0,0]==0)
    check(no_advance.all(),"baseline control")
    report("b2_account_"+tag,root=b.SPLITS[tag][0],parents=n,labels=cf.decisions.FIELDS,attribution=result,
          source=sha(Path(__file__)),replication=sha(cf.DIR/(tag+"_picks.npz")))
    print(tag,result['decision']['changed'],result['decision']['early'],result['decision']['late'])
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:regressive(tag)
