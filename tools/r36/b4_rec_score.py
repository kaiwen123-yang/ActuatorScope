"""One-time control-policy decomposition at the first causal disagreement, from all five re-executed branches."""
from common import *
import b4_recourse as rec,b2_valuebase as v,b2_plant as b,b2_confirm as paired,abc_score as bs
import sys
def rows(tag):
    with np.load(rec.path(tag))as q:
        v0={k:q[k]for k in q if k!="sig"}
        ver=q["sig"]
    all_=[sha(rec.ptr(tag,i,k))for i in range(0,b.SPLITS[tag][1],32)for k in ("avg",*rec.CHALLENGERS)]
    np.testing.assert_array_equal(ver,[*rec.src(),*all_])
    return v0
def eligible(delta):return (delta[...,0]<-1.e-7)&(delta[...,1:]<=1.e-10).all(-1)
def quantify(n,idx,change,w):
    full=np.zeros((n*6,9));full[idx]=change
    check(np.unique(idx).size==len(idx),"one action per case")
    zero=np.zeros_like(full)
    core=paired.contrast(zero,full,w)
    # Empty or very small subsets are diagnostic only, never a generalization claim.
    return dict(changed=len(idx),gain=core["gain"],interval=[core["lo"][0],core["hi"][0]],
        by_case=core["by_case"],groups=core["groups_meeting_direction"],trade=core["trade"],
        improved=core["gain_no_trade"],loss=int(eligible(-full).sum()),worst=float(full[:,0].max()),
        parents_higher=int((full[:,1:]>1.e-10).reshape(n,6,8).any((1,2)).sum()))
def run(tag):
    verify();r=rows(tag);n=b.SPLITS[tag][1];w=bs.draws(n).astype(float)
    total=len(r["index"]);u=np.arange(total);c=r["cut"]
    primary=r["moves"][u,c]
    actions=r["revert_truth"][:,:,v.IDX]
    ref=r["actual"][:,v.IDX]
    fine=r["revert_fine"][:,:,v.IDX]
    predicted=r["model"]
    true=actions-ref[:,None]
    oracle=eligible(true)
    tables={}
    for j,key in enumerate(rec.CHALLENGERS):
        action=r["exits"][:,j]
        ok=(action>=0)&(action//5==c)
        take=action%5
        delta=predicted[u,j,take]-predicted[u,j,primary]
        authorized=ok&eligible(delta)
        permanent=r["following"][:,j,v.IDX]-ref
        once=true[u,take]
        actual8=fine[u,take]-fine[u,primary]
        best=np.where(oracle,true[:,:,0],np.inf).argmin(1)
        best=np.where(oracle.any(1),best,primary)
        values={}
        for name,value,pick in (("permanent",permanent,ok),("restore",once,ok),
                      ("future",permanent-once,ok),("switch",permanent,authorized),
                      ("accept_once",once,authorized),("replay8",actual8,authorized),
                      ("oracle",true[u,best],ok&(best!=primary))):
            values[name]=quantify(n,r["index"][pick],value[pick],w)
        check(np.allclose(np.array(values["restore"]["gain"])+values["future"]["gain"],
                         values["permanent"]["gain"]),"difference")
        effect=(once[:,0]*permanent[:,0]<0)&(abs(once[:,0])>1.e-7)&(abs(permanent[:,0])>1.e-7)
        values.update(changes=int((ok&effect).sum()),later=int((ok&((r["revert_moves"][u,take]!=r["moves"]).sum(1)>1)).sum()),
                  restored_mae=np.abs((once-delta)[ok]).mean(0).tolist(),
                  permanent_mae=np.abs((permanent-delta)[ok]).mean(0).tolist(),
                  eligible=int(authorized.sum()),first_count=int(ok.sum()))
        tables[key]=values
        print(tag,key,int(ok.sum()),int(authorized.sum()),values["later"],values["changes"],
              np.round([values[k]["gain"][0]for k in ("permanent","restore","future","switch","accept_once","oracle")],5),
              values["accept_once"]["trade"],flush=True)
    report("b4_recourse_"+tag,n=n,root=b.SPLITS[tag][0],cuts=total,common_trajectories=int(np.unique(r["index"]).size),
        decisions=5*total,tables=tables,version=[*rec.src(),sha(Path(paired.__file__)),sha(Path(__file__))])
if __name__=="__main__":
    for tag in sys.argv[1:]:
        check(tag in ("dev","cal"),"development")
        run(tag)
