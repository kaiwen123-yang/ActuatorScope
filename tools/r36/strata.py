"""Re-score existing D7 predictions, stratifying by the joint task/drive/perturbation cycle."""
from common import *
import support as b
def run():
    verify()
    rng=np.random.default_rng(362103)
    idx=np.arange(2048).reshape(16,128)
    cal=np.zeros(2048,bool)
    for ids in idx.T:cal[rng.choice(ids,8,replace=False)]=True
    check(cal.sum()==1024 and np.all(np.bincount(np.flatnonzero(cal)%128)==8),"stratification")
    strata=np.arange(2048)//4%8
    original=np.arange(2048)%8<4
    counts=lambda mask:np.bincount(strata[mask],minlength=8).tolist()
    out={}
    for tag in ("standard","offset"):
        z=np.load(b.DIR/f"random_{tag}.npz")["stats"]
        check(z.shape==(32,4,2048,7) and np.isfinite(z).all(),"shape")
        if tag=="standard":
            margins=np.quantile(z[:,:,cal,3],.95,axis=2,method="higher").clip(min=0)
        hold=~cal if tag=="standard" else np.ones(2048,bool)
        rows={}
        for i,temp in enumerate((.25,.5,1.,2.)):
            a=z[:,i,hold];upper=a[:,:,3]-margins[:,i,None]
            rows[str(temp)]=dict(n=int(hold.sum()),avg_margin_Nm=float(margins[:,i].mean()),
                raw=float(np.mean(a[:,:,3]<=0)),calibrated=float(np.mean(upper<=0)),
                calibrated_worst_drive=min(float(np.mean(upper[:,strata[hold]==g]<=0)) for g in range(8)),
                avg_over_Nm=float(np.maximum(-upper,0).mean()),avg_short_Nm=float(np.maximum(upper,0).mean()),
                regret=float(a[:,:,0].mean()),under=float(a[:,:,1].mean()))
        out[tag]=rows
    report("d7b",counts_old=counts(original),counts_new=counts(cal),groups=out)
if __name__=="__main__":run()
