"""Lower bound on computation for a stored plan. This does not simulate scheduler release."""
from mx_dxsurfplan import *

def check(out):
    batches=[dict(np.load(verify(DIR/f"dxsurfplan/p{i}")/"closed.npz"))for i in range(0,SCTRL_N,SCTRL_STEP)]
    clock=np.concatenate([q["diagnostics"] for q in batches])
    actual=np.concatenate([q["metrics"] for q in batches])
    table=[]
    for j,k in enumerate(SCTRL_OPTIONS[1:],1):
        time_ms=clock[:,j,-1]
        assert np.all(np.isfinite(time_ms))and np.all(time_ms>0.)
        count=joint_contact(actual[:,:,:,j],actual[:,:,:,0])["joint"].all(-1)
        changed=clock[:,j,5]>1.e-10
        assert not count[~changed].any()
        table.append(dict(method=k,n=len(time_ms),changed=int(changed.sum()),
            screen_median_ms=np.median(time_ms),screen_p95_ms=np.quantile(time_ms,.95),
            late=int((time_ms>50.).sum()),late_changed=int((changed&(time_ms>50.)).sum()),
            conditions=int(count.size),strict_offline=int(count.sum()),
            strict_within_screen=int(count[time_ms<=50.].sum()),
            repeated_within_screen=int(count[time_ms<=50.].all(-1).sum())))
    export(out/"lower.csv",table)
    result(dict(n=len(clock),messages=SCTRL_OPTIONS[1:],budget_ms=50,
        included=["candidate_plan","screen_plan"],excluded=["observation","linearise","communication","scheduler"]))

def plan():
    verify_graph("dxsurfplan",True)
    return {"summary":Task("mx_dxspcheck.py",("summary",),files=("mx_dxsurfplan.py","dx_surfacefold.py",
           "dx_surfacepath.py","dx_hnoise.py",DIR/"dxsurfplan/summary/done.json"))}

if __name__=="__main__":check(Path(os.environ["MX_OUT"]))
