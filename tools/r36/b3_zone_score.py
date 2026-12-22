"""Use the same comparison stack for all closed-loop policies, including commissioning and tails."""
from common import *
import b3_judge as score,b3_frontier as frontier,b2_plant as b,abc_score as bs
import sys
def region(tag,i):
    out=score.direct(tag,i)
    for mode in ("sector","volume"):
        with np.load(frontier.path(tag,mode,i)) as q:
            np.testing.assert_array_equal(q["sig"],frontier.sig(tag,i,mode))
            out[mode]=(q["truth"],q["fine"],q["moves"],(q["base"]!=q["moves"]).sum(1))
    return out
def compare(tag):
    verify();check(tag in ("dev","cal"),"seen folds")
    results=score.get(tag,region)
    methods={k:score.describe(x)for k,x in results.items()}
    weights=bs.draws(b.SPLITS[tag][1]).astype(float)
    pairs={}
    for ref in ("refit","point12","robust12","avg12","low12"):
        for k in ("sector","volume"):
            q=score.compare(results[ref],results[k],weights)
            pairs[k+"_vs_"+ref]=q;v=q['contrast']
            print(tag,k,ref,np.round([v["gain"][0],v["lo"][0],v["hi"][0]],6),v["trade"],
               q["individual_higher"],v["groups_meeting_direction"],q["simultaneous"]["supported"],flush=True)
    report("b3_zone_"+tag,root=b.SPLITS[tag][0],parents=b.SPLITS[tag][1],methods=methods,pairs=pairs,
           version=[*frontier.src(),sha(Path(score.__file__)),sha(Path(__file__))])
if __name__=="__main__":
    for tag in sys.argv[1:]:compare(tag)
