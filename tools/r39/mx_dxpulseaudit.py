"""Decompose a paid probe into the marginal use of one packet and everything that remains when it is masked."""
from mx_dxjointpulse import *

def plan():
    verify_graph("dxjointpulse",True)
    f=ABCFILES+("mx_dxjointpulse.py",DIR/"dxjointpulse/summary/done.json")
    return {"summary":Task("mx_dxpulseaudit.py",files=f)}
def report(out):
    packets=[dict(np.load(verify(DIR/f"dxjointpulse/p{i}")/"trials.npz"))for i in range(0,ABC_N,ABC_STEP)]
    M=np.concatenate([v["y"]for v in packets])
    Z=np.concatenate([v["h"]for v in packets])
    keys=("force_all_N","force_slide_N","xy_slide_mm","peak_N","sensing_abs_N","cost","over5")
    def selected(policy,model,guard=False):
        return GRID_ABC.index((policy,model,"paired",guard))
    b=M[:,:,:,0];rows=[];checks=[];tests=[]
    def table(policy,model):
        idx=selected(policy,model)
        v=M[:,:,:,idx]
        p=joint_contact(v,b)
        return np.stack([v[...,0],v[...,1],v[...,3],v[...,4],abs(Z[:,:,:,idx,17]),preference(v),
                 p["over5"].astype(float)],axis=-1).mean(2)
    for model,read,mask in (("gate_features","directed","withdraw"),("gate_features","forced","muted"),
                            ("physical","forced","muted")):
        y=table(read,model);w=table(mask,model);v=table("natural",model)
        first=selected(read,model);alt=selected(mask,model)
        onset=(Z[:,:,:,first,0]>0.).all(2)
        assert np.array_equal(Z[:,:,:,first,0],Z[:,:,:,alt,0])
        if (~onset).any():
            off=(Z[:,:,:,first,0]==0.).all(2)
            if off.any():np.testing.assert_array_equal(y[off],v[off])
        checks.append(abs((y-v)-(y-w)-(w-v)).max())
        for stage in ("all",*STAGES):
            indexes=list(range(3))if stage=="all"else [STAGES.index(stage)]
            for name,a in (("total",y-v),("read_given_pulse",y-w),("pulse_with_replacement",w-v)):
                sample=a[:,indexes].mean(1)
                for j,k in enumerate(keys):
                    tests.append((dict(model=model,action=read,mask=mask,group=stage,term=name,metric=k,
                               fired=int(onset[:,indexes].sum()),conditions=ABC_N*len(indexes)),sample[:,j]))
    for name,a in tests:
        pad=student.ppf(1.-.025/len(tests),len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
        rows.append(dict(**name,n=len(a),delta=a.mean(),lo=a.mean()-pad,hi=a.mean()+pad,
                      lower=int((a< -1.e-10).sum()),higher=int((a>1.e-10).sum())))
    export(out/"split.csv",rows)
    result(dict(n=ABC_N,comparisons=len(tests),max_sum_error=float(max(checks))))
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
