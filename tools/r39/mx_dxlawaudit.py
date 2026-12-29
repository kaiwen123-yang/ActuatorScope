"""Calibrate the interpretation of an axis-wise relative change.
Compare action pairs on exactly the same histories before drawing controller conclusions.
"""
import json
from mx_dxlawctl import *
from mx_dxforkforce import ffblocks
from scipy.stats import t as student

def plan():
    for k in ("dxlawctl","dxlawscore"):verify_graph(k,True)
    return {"summary":Task("mx_dxlawaudit.py",files=F_FILES+("mx_dxlawctl.py",DIR/"dxlawctl/summary/done.json"))}

def main(out):
    v=np.concatenate([np.load(verify(DIR/"dxlawctl"/f"p{i}")/"scores.npz")["metrics"]for i in range(0,TESTCOUNT,B_SIZE)])
    rows=[]
    for j,k in enumerate(EVALUATED):
        d=(v[:,:,:,j,16:]-v[:,:,:,0,16:]).reshape(TESTCOUNT,3,2,4,6)
        base=v[:,:,:,0,16:].reshape(TESTCOUNT,3,2,4,6)
        over=(d>.05*base+1.e-7).any(2)
        any0=(d>1.e-7).any(2)
        for joint in range(6):
            for q,label in enumerate(("current_rms_A","shaft_rms_Nm","current_peak_A","shaft_peak_Nm")):
                delta=d[:,:,:,q,joint].mean(-1)
                rows.append(dict(controller=k,axis=joint+1,variable=label,n=TESTCOUNT,conditions=3*TESTCOUNT,
                    baseline_median=float(np.median(base[:,:,:,q,joint])),
                    delta_median=np.median(delta),delta_p95=np.quantile(delta,.95),maximum=delta.max(),
                    count=int(any0[:,:,q,joint].sum()),above5=int(over[:,:,q,joint].sum()),
                    any_above5_on_axis=int(over[:,:,:,joint].any(2).sum())))
    export(out/"axis.csv",rows)
    y=np.concatenate([np.load(verify(DIR/"dxforkforce"/k,False)/"post.npz")["y"]for k in ffblocks("check")]).astype(float)
    assert y.shape==(TESTCOUNT,3,12,10,29)
    # Fixed signed contrast at each of 5 normal offsets; sign-symmetric normal contrast at two lateral gains.
    boost=y[:,:,:,5:]-y[:,:,:,:5]
    edge=(y[:,:,:,[3,8]]-y[:,:,:,[4,9]])/2.
    tests=[]
    for name,d in (("tangential_gain",boost),("normal_half_span",edge)):
        for stat,h in (("signed",d),("absolute",abs(d))):
            for j,k in enumerate(FS_LABELS):
                u=h[...,j].mean((1,2,3))
                tests.append((dict(variation=name,summary=stat,metric=k,n=len(u)),u))
    pairs=[]
    for item,a in tests:
        r=student.ppf(1.-.025/len(tests),len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
        pairs.append(dict(**item,mean=a.mean(),lo=a.mean()-r,hi=a.mean()+r))
    export(out/"moments.csv",pairs)
    result(dict(seed=TEST_SEED,n=TESTCOUNT,full_controlled=3*TESTCOUNT,paired=len(pairs),
                material_programs=3,menu=MENU.tolist()))
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
