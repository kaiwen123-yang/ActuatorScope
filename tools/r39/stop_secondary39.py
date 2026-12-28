"""Secondary checks for B13. No tuning on the omitted mass or gain."""
import argparse
import json
from pathlib import Path
import numpy as np
from bam_compare39 import unpack, G, Q0, KT, R, BETA, sample
from stop_fit39 import shared, NAMES, run, split, MASSES, TICKS
from stop_score39 import read, packed, emit, fixed


def report(folder, fit, dest):
    data = unpack(folder)
    fn = shared(fit/"kernel.so")
    keys, x, q1, blind = read(fit)
    end = np.load(fit/"score_only.npz",allow_pickle=False)["end"]
    pars = [json.loads(l) for l in (fit/"stop_parameters.jsonl").read_text().splitlines()]
    assert len(pars)==81
    # Verify that a first .75 from zero can use the same target as the fit stage.
    rising = np.empty_like(x[:,:,0])
    rising_label = np.empty(len(keys))
    prelabels = []
    for i, key in enumerate(keys):
        info, raw = data[tuple(key),"steps"]
        idx = 1+np.flatnonzero(np.diff(raw[:,1]))
        t = raw[:,0]
        assert raw[idx[0],1]==raw[idx[2],1]==.75
        rising_label[i]=np.median(np.interp(t[idx[0]]+TICKS[41:49], t, raw[:,2]))
        for h in range(20):
            poll, obs=sample(raw,h)
            at=t[idx[0]]
            src=obs[poll<at-1e-10,:4].copy()
            src=src[np.r_[True,np.diff(src[:,0])>0]]
            src[:,0]-=at
            assert src[-1,1]==0. and src[-1,0]<0
            a=rising[i,h]
            a[:]=0.
            a[:6]=(*info,key[0],len(src))
            a[6:6+src.size]=src.ravel()
    # Physical sign and amplitude are assessed with the metadata mass.
    gravity=G*keys[:,1]*(keys[:,0]+x[:,0,0,1]/2)
    k=KT*BETA*keys[:,2]*x[:,0,0,3]/R
    r=lambda q:.75-q-(gravity/k)[:,None]*np.sin(q+Q0)
    r1,r2=r(q1),r(end[:,None])
    for i, (mass,length,gain) in enumerate(keys):
        prelabels.append(dict(mass_g=round(mass*1000),length_cm=round(length*100),gain=int(gain),
                    r1_mrad=np.median(r1[i])*1000,r2_mrad=r2[i,0]*1000,
                    signed_sum_mrad=np.median(r1[i]+r2[i])*1000,
                    opposite_phases=int((r1[i]*r2[i]<0).sum()),
                    larger_phases=int((abs(r2[i])>abs(r1[i])).sum())))
    transfer, fitted = [], []
    for p in pars:
        name,v,method=p["split"],p["hold"],p["method"]
        tr,te=next((tr,te)for a,b,tr,te in split(keys)if a==name and b==v)
        code=NAMES.index(method)
        coefs=np.array(p["params"])
        # No calibration on the first step of a held file. Both targets are .75.
        yr=run(fn,rising[te].reshape(-1,x.shape[-1]),code,coefs).reshape(len(te),20,49)
        e=np.median(abs(np.median(yr[:,:,41:49],2)-rising_label[te,None]),1)
        for i,ee in zip(te,e):
            transfer.append(dict(split=name,method=method,hold=v,kg=keys[i,0],arm_m=keys[i,1],
                                 gain=int(keys[i,2]),first_840_980_abs_mrad=ee*1000))
        # Ordinary linear recalibration of the endpoint residual. All parameters,
        # including residuals for calibration, use the outer training files only.
        if method not in ("LuGre_load","GMS_load","stop_load"):
            continue
        for mi in (0,1):
            z=packed(x,keys,blind,mi,0,slice(None))
            a=run(fn,z,code,coefs).reshape(len(keys),20,49)
            qhat=np.median(a[:,:,41:49],2)
            _,eq,_,last=fixed(z,q1)
            f=np.stack((last,eq,1/np.broadcast_to(keys[:,2,None],eq.shape),
                        q1-eq, qhat-eq),2)
            corrected=[]
            for phase in range(20):
                w=f[:,phase]
                s=(w-w[tr].mean(0))/np.maximum(w[tr].std(0),1.e-8)
                y=end[tr]-qhat[tr,phase]
                coeff=np.linalg.solve(s[tr].T@s[tr]+len(tr)*.1*np.eye(s.shape[1]),
                                      s[tr].T@(y-y.mean()))
                corrected.append(qhat[te,phase]+y.mean()+s[te]@coeff)
            err=np.median(abs(np.array(corrected).T-end[te,None]),1)
            for i,ee in zip(te,err):
                fitted.append(dict(split=name,method=method,mass=MASSES[mi],hold=v,
                      kg=keys[i,0],arm_m=keys[i,1],gain=int(keys[i,2]),corrected_mrad=ee*1000))
    assert len(transfer)==1080 and len(fitted)==720
    dest.mkdir(exist_ok=True,parents=True)
    emit(dest,"stop_sign.csv",prelabels)
    emit(dest,"stop_rising.csv",transfer)
    emit(dest,"stop_linear.csv",fitted)
    print("Secondary checks",len(prelabels),len(transfer),len(fitted))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("input","fit","output"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    assert __debug__
    report(a.input,a.fit,a.output)
