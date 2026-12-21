"""D17 cross-check. Build separate training and validation views. Fit each axis with SciPy."""
from common import *
import pilot, probe, samehorizon as src, simple, innovation
import torch as t

def views(tag,h,j):
    families=np.load(DATA/("families_"+tag+".npz"))["family"]
    C,M,y,ids,_=innovation.sample("H_"+tag,h)
    keep=(families[ids]!=j) if tag=="train" else (families[ids]==j)
    return C[keep],M[keep],y[keep]

@t.inference_mode()
def check_views():
    verify();t.set_num_threads(1)
    largest=0.
    for h in (1,2):
        for j in range(12):
            tr=views("train",h,j)
            va=views("validation",h,j)
            c,m,y=[np.concatenate([a,b]) for a,b in zip(tr,va)]
            mask=np.arange(len(y))<len(tr[0])
            ref=np.load(src.ROOT/f"3601_{j}.npz")
            check(ref["digest"].item()==sha(Path(src.__file__)),"code")
            inputs={"current":c,"raw":np.concatenate([c,m],2)}
            if j==0:
                net=probe.frozen("signed",3601,"T6")
                feat=[]
                for part in ("train","validation"):
                    data=pilot.sample("H_"+part)
                    fam=t.as_tensor(np.load(DATA/("families_"+part+".npz"))["family"],device="cuda")[data[-1]]
                    selected=(fam!=j) if part=="train" else (fam==j)
                    if part=="train":
                        sx,su,_=pilot.scales(data,t.nonzero(selected).flatten())
                    ids=src.shapes(part,h*2)
                    rows=ids[selected[ids]]
                    x,u=data[0][rows],data[1][rows]
                    np.testing.assert_allclose(x[:,:,-1,3].cpu().numpy(),(tr if part=="train" else va)[0][:,:,0])
                    z=t.cat([net((a/sx[:,None]).clamp(-12,12),(b/su).clamp(-12,12),pilot.odds(a)[0])
                             for a,b in zip(x.split(512),u.split(512))])
                    feat.append(z.cpu().numpy())
                inputs["signed_T6"]=np.concatenate([c,m,np.concatenate(feat)],2)
            for name,f in inputs.items():
                err=[]
                for k in range(6):
                    z=simple.scale(f[:,k],mask).clip(-5,5)
                    pred=simple.ridge(z,y[:,k],mask,.1)
                    err.append(1000*np.mean(np.abs(pred[~mask]-y[~mask,k])))
                score=np.r_[np.mean(err),err]
                gap=float(np.abs(score-ref[f"{h*2}_{name}"]).max())
                check(gap<.001,"held trajectory")
                largest=max(largest,gap)
    print("D17 50 vectors (350 fields), maximum discrepancy mA",largest)
if __name__=="__main__":check_views()
