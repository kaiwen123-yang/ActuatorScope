"""Time-resolved sensor and shaft diagnostics. Remove identifying labels before calling infer."""
from mx_vbfit import *
from mx_vbfit import data,anchor,targets,models,infer,MODES
PHASES=dict(clear=(0,7),load=(7,20),slide=(20,46),rise=(46,58),release=(58,64),
            plan=(24,25),update=(32,33),all=(0,64))
def grade(out):
    scores=[];matched=[];gap=0.
    for s in ("cal","dev"):
        d=data(s);x=d["x"];n=len(x);truth=targets(d);raw=anchor(x)
        for k in ("prior",*MODES):
            if k=="prior":pred=raw.copy();spread=None
            else:
                bank=models(k);a=x.reshape(-1,64,178)
                y,b,v=infer(a,bank);pred=y.reshape(truth.shape);spread=b.reshape(truth.shape)
                u=a[:10].copy();u[:,25:]=0.
                g=float(abs(infer(u,bank)[0][:,:25]-y[:10,:25]).max());gap=max(g,gap);assert g<1.e-5
                u=a[:10].copy();u[:,33:]=0.
                g=float(abs(infer(u,bank)[0][:,:33]-y[:10,:33]).max());gap=max(gap,g);assert g<1.e-5
            err=pred-truth
            for label,idx in ([("all",np.arange(n))]if s=="cal"else [("all",np.arange(n)),("known",np.flatnonzero(np.arange(n)%4<2)),("novel",np.flatnonzero(np.arange(n)%4>=2))]):
                for phase,(lo,hi)in PHASES.items():
                    z=(idx,slice(None),slice(None),slice(lo,hi));e=err[z];t=truth[z];p=pred[z]
                    mean=lambda v:float(np.mean(v))
                    mae=lambda v:mean(abs(v))
                    blank=t[...,53]<=1.e-7;bias=p[...,53][blank]
                    coverage=""if spread is None else mean(abs(e[...,53])<=1.645*spread[z][...,53])
                    metrics=dict(force_mN=mae(e[...,53])*1000.,speed_mrad_s=mae(e[...,54:60])*1000.,
                      torque_mNm=mae(e[...,60:66])*1000.,gain_mae=mae(e[...,:6]),level_mm=mae(e[...,6]),
                      current_peak_mA=mae(e[...,67:73])*1000.,torque_peak_mNm=mae(e[...,73:79])*1000.,
                      J1_peak_mNm=mae(e[...,73])*1000.,peak_under5=mean((p[...,73]+1.e-7)<.95*t[...,73]),
                      zero=int(blank.sum()),free_force_mN=mae(bias)*1000. if len(bias)else "",
                      false_contact=mean(bias>.10)if len(bias)else "",interval_90=coverage)
                    scores.append(dict(split=s,group=label,method=k,phase=phase,n=len(idx),**metrics))
                    for contrast,de in (("gain",e[:,1]-e[:,0]),("probe",e[:,:,1]-e[:,:,0]),("pose",e[:,:,2]-e[:,:,0])):
                        matched.append(dict(split=s,group=label,method=k,phase=phase,contrast=contrast,n=len(idx),
                            force_diff_mN=mae(de[...,53])*1000.,torque_diff_mNm=mae(de[...,60:66])*1000.,gain_diff=mae(de[...,:6])))
    export(out/"state.csv",scores);export(out/"changes.csv",matched)
    result(dict(causal=gap,scores=len(scores),n=168,steps=64))
def plan():
    files=FF+("mx_vbcheck.py",DIR/"vbfit/summary/done.json",*tuple(p for k in MODES for p in receipt(k)),
         *tuple(DIR/"vbdata"/key(s,i)/"done.json"for s,i in groups()if s!="fit"))
    return {"summary":Task("mx_vbcheck.py",files=files)}
if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
