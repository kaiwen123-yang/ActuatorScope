"""Localize the observed burden tradeoff for the single selected system. No controller fitting."""
from mx_flow import Task,DIR,verify,result
from mx_yyrepeat import groups,unit,LABELS
from qx_stats import export
from dx_contactctl import joint_contact,DRY
import os,numpy as np
from pathlib import Path
NAMES=tuple(k+str(i) for k in ("I_rms","T_rms","I_peak","T_peak") for i in range(1,7))
def plan():
    deps=tuple(DIR/"yyrepeat"/unit(*q)/"done.json"for q in groups())
    return {"summary":Task("mx_yyaxis.py",files=("mx_yyrepeat.py","qx_stats.py","dx_contactctl.py",*deps,DIR/"yyrepeat/summary/done.json"))}
def localize():
    def one(h,d,j):
        with np.load(verify(DIR/"yyrepeat"/unit(h,d,j))/"observed.npz")as f:return f["y"]
    y=np.stack([np.stack([np.concatenate([one(h,d,j)for j in (0,17)])for d in (2,4)])for h in range(3)])
    assert y.shape==(3,2,34,2,5,40)and np.isfinite(y).all()
    rows=[];summary=[]
    for subset,sl in (("original",slice(0,2)),("new",slice(2,34))):
        for mode,val in enumerate(LABELS[1:],1):
            v=y[:,:,sl,:,mode].transpose(2,0,1,3,4).reshape(-1,12,40)
            b=y[:,:,sl,:,0].transpose(2,0,1,3,4).reshape(-1,12,40)
            z=joint_contact(v,b)
            assert z["task"].all()
            d=v[...,16:]-b[...,16:];m=d>DRY
            assert np.array_equal(~m.any(-1),z["joint"])
            base=b[...,16:];assert base.min()>0
            p=(d-.05*base)>DRY
            assert np.array_equal(p.any(-1),z["over5"])
            a=m.any(1)
            for j,k in enumerate(NAMES):
                fail=a[:,j];sole=(a.sum(-1)==1)&fail
                rows.append(dict(subset=subset,method=val,channel=k,n=len(a),draws_failed=int(fail.sum()),
                       sole_failure=int(sole.sum()),cells=int(m[:,:,j].sum()),over5=int(p[:,:,j].any(1).sum()),
                       worst_change_milli=float(1000*d[:,:,j].max()),worst_pct=float(100*(d[:,:,j]/base[:,:,j]).max())))
            for tag,ix in [("rms",np.arange(12)),("peak",np.arange(12,24)),("current",np.tile(np.arange(6),2)+np.repeat([0,12],6)),("torque",np.tile(np.arange(6),2)+np.repeat([6,18],6))]+[("J"+str(i+1),np.arange(i,24,6))for i in range(6)]:
                same=a[:,ix].any(1)
                other=np.delete(a,ix,axis=1).any(1)
                assert np.array_equal(~(same|other),z["joint"].all(1))
                summary.append(dict(subset=subset,method=val,group=tag,n=len(a),failed=int(same.sum()),only=int((same&~other).sum()),
                       other_only=int((other&~same).sum()),both=int((same&other).sum()),complete=int((~same&~other).sum())))
    return rows,summary
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);rows,s=localize()
    export(out/"channels.csv",rows);export(out/"unions.csv",s)
    result(dict(index=45,systems=1,draws=34,settings=12,readouts=24,rows=len(rows),unions=len(s)))
