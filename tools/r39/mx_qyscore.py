"""Evaluate frozen predicted command corrections and action effects on the two fresh development roots."""
from mx_qyarena import (GRID,name,key,DIR,SLOTS,FORE,POL,Task,verify,result,Path,sys,np,os,json)
from mx_qxscore import tables,drift
from qx_stats import export,compare,receipt
def rms(e):return np.sqrt((e*e).mean(tuple(range(1,e.ndim))))*1000
def score(out):
    assert all((r,i)==(4070051+j//72,j%72)for j,(r,i)in enumerate(GRID))
    allx=[];ally=[];calls=0
    for r,i in GRID:
        f=verify(DIR/"qyarena"/name(r,i));p=verify(DIR/"qyarena"/key(r,i))
        with np.load(p/"sealed.npz")as t:
            z={k:t[k][i%6]for k in t.files}
        v=dict(np.load(f/"truth.npz"));np.testing.assert_array_equal(z["pick"],v["pick"])
        calls+=json.loads((f/"result.json").read_text())["calls"]
        ids=np.concatenate((np.broadcast_to(np.arange(8),(3,8)),z["pick"]),1)
        y=np.take_along_axis(v["y"],ids[:,None,:,None],axis=2)
        ally.append(y)
        e=z["command"].transpose(1,0,2,3,4)[:,:,None,:6]-v["cmd"][None,:,:,:6]
        assert e.shape==(7,3,4,6,39,6)
        a=e[:,:,:,1:]-e[:,:,:,:1]
        u=np.stack([rms(e),rms(a),rms(e[...,:5,:]),rms(e[...,5:,:])],1)
        x=drift(z["wave"],v["wave"])
        allx.append(np.concatenate([u,x],1))
    y=np.stack(ally);methods=[*SLOTS,*["sel_"+s for s in POL]]
    fields=["cmd_mrad","dcmd_mrad","first5_mrad","later_mrad","force_N","current_A","shaft_Nm",
            "dforce_N","dcurrent_A","dshaft_Nm","dIpeak_A","dTpeak_Nm"]
    q,z=compare(FORE,np.stack(allx),fields,[("returning",t)for t in FORE if t!="returning"])
    export(out/"prediction.csv",q);export(out/"prediction_pairs.csv",z)
    pairs=[("sel_returning5","sel_"+m+"5")for m in ("coupled","gru","auxiliary","stopgrad","unlabelled","physical")]
    pairs.extend([("sel_returning7",m)for m in ("nr","sel_returning5","sel_gru7","sel_coupled7","sel_reject")])
    checks=tables(out,"joint",y,methods,pairs,{"five":[1,2,3,4,5],"seven":list(range(1,8)),"nr_scales":[1,6,7]})
    for path in out.glob("*.csv"):
        text=path.read_text().replace("r31,","r51,").replace("r32,","r52,")
        path.write_text(text)
    # One cohort-mask sanity check against directly grouped totals.
    assert int(checks["joint"][:72,1].sum())+int(checks["joint"][72:,1].sum())==int(checks["joint"][:,1].sum())
    return dict(roots=[4070051,4070052],n=144,logical=13824,calls=calls,
                paired=len(z),inputs=FORE,slots=SLOTS)
def plan():
    files=receipt("qyarena")+("mx_qyarena.py","mx_qxscore.py","qx_stats.py")
    return {"score":Task("mx_qyscore.py",files=files)}
if __name__=="__main__":result(score(Path(os.environ["MX_OUT"])))
