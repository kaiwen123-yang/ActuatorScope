"""Parent-paired controller, burden, integration and training-seed checks on seen panels."""
from common import *
import b2_clock_score as score,b2_confirm as stats,b2_reprice as fine,b2_data as d
import b2_valuebase as v,b2_plant as b,b2_wait_data as wait,abc_score as bs
import sys
def select(x,index):
    a=np.where(index<0,0,index)
    return x[np.arange(len(x)),a//5,a%5]*(index>=0)[:,None]
def targets(tag):
    n=b.SPLITS[tag][1]
    actual=[];dense=[]
    for i in range(0,n,32):
        with np.load(v.f.path(tag,i)) as z,np.load(fine.path(tag,i)) as h:
            np.testing.assert_array_equal(z["sig"],v.f.stamp(tag,i))
            np.testing.assert_array_equal(h["sig"],[*v.f.src(),sha(Path(fine.__file__)),sha(v.f.path(tag,i))])
            actual.append(z["response"]-z["actual"][:,None,None])
            dense.append(h["outcomes"]-h["baseline"][:,None,None])
    return np.concatenate(actual),np.concatenate(dense)
def audit(group,tag,y,hi,w):
    baseline,trial=group
    raw=y[baseline][:,v.IDX];method=y[trial][:,v.IDX]
    primary=stats.contrast(raw,method,w)
    simultaneous=stats.simultaneous(raw,method,w)
    burdens=(method[:,1:]-raw[:,1:]>1.e-10)
    rises=burdens.any(-1)
    n=len(raw)//6
    q=hi[trial][:,v.IDX]-hi[baseline][:,v.IDX]
    point=primary["gain"][0]
    print(tag,trial,baseline,np.round([point,primary["lo"][0],primary["hi"][0]],6),
          primary["groups_meeting_direction"],int(rises.sum()),int(rises.reshape(n,6).any(1).sum()),
          simultaneous["supported"],flush=True)
    return dict(reference=baseline,controller=trial,contrast=primary,simultaneous=simultaneous,
         parents_higher=int(rises.reshape(n,6).any(1).sum()),counts=burdens.sum(0).tolist(),
         by_case_rises=rises.reshape(n,6).sum(0).tolist(),
         sub8_gain=(-q.mean(0)).tolist(),sub8_increases=int((q[:,1:]>1.e-10).any(1).sum()),
         extra_fields=(y[baseline]-y[trial])[:,[5,10,11,12,13]].mean(0).tolist())
def run(tag):
    verify()
    a,_,now,_=wait.get(tag)
    names=["ref","worst1.0","worst_safe","joint_net","joint_pareto","joint_wait_0.1",
           "matched_net","plain_net","no_preview_net","no_policy_net",*[f"joint_net_{s}"for s in d.SEEDS]]
    with np.load(score.c.DIR/f"{tag}_actions.npz") as f:ids={k:f[k]for k in names}
    truth,denser=targets(tag)
    y={k:select(truth,j)for k,j in ids.items()};hi={k:select(denser,j)for k,j in ids.items()}
    for k,id in ids.items():np.testing.assert_allclose(y[k][:,v.IDX],score.measured(id,a,now),atol=1.e-7,rtol=1.e-8)
    pairs=[("ref",k)for k in names[1:]]+[(k,"joint_net")for k in ("plain_net","matched_net","worst_safe")]
    n=len(a)//6
    w=bs.draws(n).astype(float)
    tables=[audit(pair,tag,y,hi,w)for pair in pairs]
    report("b2_arrival_"+tag,root=b.SPLITS[tag][0],parents=n,pairs=tables,
          receipt={k:{str(s):sha(score.c.model_path(k,s))for s in d.SEEDS}for k in score.c.MODES},
          version=[*score.c.src(),sha(Path(score.__file__)),sha(Path(__file__))])
if __name__=="__main__":
    for tag in sys.argv[1:]:run(tag)
