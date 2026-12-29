"""Audit end-to-end software packet times, including first reference setup and late replacements."""
from mx_dxsignal import *

def plan():
    verify_graph("dxsignal",True)
    files=LIVE_FILES+("mx_dxsignal.py",DIR/"dxsignal/summary/done.json")
    return {"summary":Task("mx_dxsignalcheck.py",files=files)}

def main(out):
    chunks=list(range(0,N_CLOCK,4))
    p=verify(DIR/"dxsignal/clock")
    data=[dict(np.load(p/f"p{i}.npz"))for i in chunks]
    online={k:np.concatenate([r[k]for r in data])for k in data[0]}
    actual=np.concatenate([np.load(verify(DIR/f"dxsignal/a{i}")/"actual.npz")["real"]for i in chunks])
    rows=[];paired=[]
    base=actual[:,:,0]
    for j,k in enumerate(TIMING_METHOD):
        timing=online["timing"][:,j]
        accepted=online["selected"][:,j]
        requested=online["proposed"][:,j]
        late=timing[:,list(FORK_TICKS),0]>50.
        np.testing.assert_array_equal(accepted,np.where(late,0,requested))
        full=actual[:,:,1+j]
        loose=actual[:,:,1+j+len(TIMING_METHOD)]
        task=joint_contact(full,base)["task"].all(1)
        all_ok=(timing[:,:,0]<=50.).all(1)
        low_ok=(timing[:,:,4]<=50.).all(1)
        rows.append(dict(method=k,parents=N_CLOCK,decisions=late.size,
                 proposals=int((requested!=0).sum()),rejected=int((late&(requested!=0)).sum()),
                 late=int(late.sum()),late_zero=int((late&(requested==0)).sum()),
                 all_computation_in_time=int(all_ok.sum()),all_low_in_time=int(low_ok.sum()),
                 all_decisions_in_time=int((~late.any(1)).sum()),first_late=int((timing[:,0,0]>50.).sum()),
                 packets_late=int((timing[:,:,0]>50.).sum()),packets=timing[:,:,0].size,
                 max_low_ms=timing[:,:,4].max(),max_full_ms=timing[:,:,0].max(),
                 minimum_CPU=online["cpu"][:,j].min(),maximum_CPU=online["cpu"][:,j].max(),
                 task=int(task.sum()),task_on_time=int((task&all_ok).sum()),
                 task_low_and_choice=int((task&low_ok&~late.any(1)).sum()),
                 changed_loss=int((abs(full[:,:,0]-loose[:,:,0])>1.e-9).any(1).sum())))
        for name,ref in (("unpaced",loose),("fixed",base)):
            for m in (0,1,2,3,4,5,9):
                d=(full[:,:,m]-ref[:,:,m]).mean(1)
                paired.append((dict(method=k,base=name,metric=NAMES_C[m]),d))
    tests=[]
    for tag,d in paired:
        r=student.ppf(1.-.025/len(paired),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        tests.append(dict(**tag,n=len(d),mean=d.mean(),lo=d.mean()-r,hi=d.mean()+r))
    export(out/"clock.csv",rows)
    export(out/"paired.csv",tests)
    result(dict(methods=TIMING_METHOD,parents=N_CLOCK,tests=len(paired),packets=int(online["timing"][...,0].size)))
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
