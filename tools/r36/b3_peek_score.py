"""Compare progressively stronger oracle information without substituting it into actual predictors."""
from common import *
import b3_peek as oracle,b3_judge as judge,b2_plant as b,b2_valuebase as v,abc_score as bs
import sys
def section(tag,i):
    rows=judge.direct(tag,i)
    residual={}
    for key in oracle.MODES:
        with np.load(oracle.path(tag,i,key))as s:
            np.testing.assert_array_equal(s["sig"],oracle.sig(tag,i,key))
            y=s["truth"];x=s["actions"];j=s["default"]
            rows[key]=(y,s["fine"],x,(x!=j).sum(1))
            predicted=s["forecast"].sum(1)
            actual=(y-rows["refit"][0])[:,v.IDX]
            residual[key]=np.stack([predicted,actual],1)
    return rows,residual
def run(tag):
    n=b.SPLITS[tag][1];w=bs.draws(n).astype(float)
    parts,res=zip(*[section(tag,i)for i in range(0,n,32)])
    rows=judge.join(parts)
    out={};checklist={};detail={k:judge.describe(x)for k,x in rows.items()}
    for mode in oracle.MODES:
        pred,actual=np.concatenate([z[mode]for z in res]).transpose(1,0,2)
        checklist[mode]=dict(net_forecast=pred.mean(0).tolist(),actual=actual.mean(0).tolist(),
                    average_error=abs(pred-actual).mean(0).tolist(),maximum_error=abs(pred-actual).max(0).tolist(),
                    harm=(actual>1.e-10).sum(0).tolist())
        if mode=="clairvoyant":
            np.testing.assert_allclose(actual,pred,atol=1.e-7,rtol=1.e-8)
            check((actual<=1.e-10).all(),"true recourse")
        for ref in ("refit","point12","avg12"):
            key=mode+"_vs_"+ref
            q=judge.compare(rows[ref],rows[mode],w)
            out[key]=q
            r=q["contrast"];print(tag,key,np.round([r["gain"][0],r["lo"][0],r["hi"][0]],6),
                 r["trade"],q["regressions"],q["fine_higher"],r["groups_meeting_direction"],flush=True)
    for a,b0 in zip(oracle.MODES,oracle.MODES[1:]):
        out[b0+"_vs_"+a]=judge.compare(rows[a],rows[b0],w)
    report("b3_oracle_"+tag,parents=n,root=b.SPLITS[tag][0],oracle_only=True,
            checks=checklist,methods=detail,pairs=out,signatures=[*oracle.src(),sha(Path(__file__)),sha(Path(judge.__file__))])
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:
        check(tag in ("dev","cal"),"seen only")
        run(tag)
