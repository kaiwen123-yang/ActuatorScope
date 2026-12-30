"""Check the common error identity using paired signed time traces, before direct metric correction."""
from mx_lhscore import *
def run(out):
    rows=[];pairs=[];tests=[];worst=0.
    for part in ("random","proposals"):
        z=read_labels(part)[0].astype(float)[...,5:,:15]
        series={}
        for k in NAMES:
            x=np.load(verify(DIR/"lhscore"/k)/(part+".npz"))["trace"]
            # Subtract two errors under the same supplied feedback history, before averaging.
            for name,sl in (("force_N",slice(0,1)),("xy_mm",slice(1,3)),("current_A",slice(3,9)),("shaft_Nm",slice(9,15))):
                err=x[...,sl].astype(float)-z[None,...,sl]
                a=err[:,:,:,1:];b=np.broadcast_to(err[:,:,:,:1],a.shape)
                mean=lambda u:u.reshape(len(x),len(z),-1).mean((0,2))
                aa=mean(a*a);bb=mean(b*b);ab=mean(a*b);direct=mean((a-b)**2)
                gap=float(abs(direct-aa-bb+2*ab).max());assert gap<1.e-8
                worst=max(worst,gap)
                series[k,name]=np.sqrt(direct)
                rows.append(dict(split=part,method=k,channel=name,n=len(z),
                      changed_mse=aa.mean(),base_mse=bb.mean(),cross=ab.mean(),effect_mse=direct.mean(),
                      uncentered_similarity=ab.mean()/np.sqrt(aa.mean()*bb.mean()),
                      effect_rms_parent=np.sqrt(direct).mean(),identity_error=gap))
        for k,ref in (("policy_split","policy_twin"),("policy_signed","policy_independent"),
                      ("random_split","random_twin"),("policy_signed","kv_late")):
            for name in ("force_N","xy_mm","current_A","shaft_Nm"):
                tests.append((dict(split=part,method=k,reference=ref,channel=name),series[k,name]-series[ref,name]))
    for r,v in tests:
        h=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**r,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h,lower=int((v<0).sum())))
    export(out/"decomposition.csv",rows);export(out/"pairs.csv",pairs)
    result(dict(tests=len(tests),rows=len(rows),max_error=worst))
def plan():
    verify_graph("lhscore",True)
    return {"summary":Task("mx_lhcovar.py",("summary",),files=XFILES+("mx_lhscore.py",DIR/"lhscore/summary/done.json"))}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
