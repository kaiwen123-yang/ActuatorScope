"""Paced verification of the fused paired-statistics implementation against the original serial evaluator."""
from nr_fast import *
import mx_nrclock as baseline
from dataclasses import replace
from mx_flow import summary
def parity():
    def read(root):
        records=[dict(np.load(root/f"t{i}.npz"))for i in range(0,N,baseline.BATCH)]
        return {k:np.concatenate([r[k]for r in records])for k in ("cmd","bank","y","flags","mask")}
    a=read(verify(DIR/"nrclock/timed"));b=read(dep("timed"))
    common=~(a["mask"]|b["mask"])
    pre=common[:,:20].all(1)
    gap=float(abs(a["bank"][pre]-b["bank"][pre]).max())
    assert gap<1.e-9
    equal=common.all(1)&(a["flags"][:,2]==b["flags"][:,2])
    for k in ("cmd","y"):np.testing.assert_allclose(a[k][equal],b[k][equal],atol=1.e-7,rtol=0.)
    values=b["flags"][:,5]-a["flags"][:,5]
    result(dict(n=N,checks=int(pre.sum()),arrays=int(pre.sum()*12),maximum_gap=gap,
        identical=int(equal.sum()),faster=int((values<0.).sum()),median_delta=float(np.median(values)),
        gained=int(((b["flags"][:,3]>0)&(a["flags"][:,3]==0)).sum()),lost=int(((a["flags"][:,3]>0)&(b["flags"][:,3]==0)).sum())))
def plan():
    verify_graph("nrclock",True)
    jobs={k:replace(t,script="mx_nrfast.py",files=FAST_FILES+(DIR/"nrclock/summary/done.json",)if k=="timed"else ())
          for k,t in baseline.plan().items()if k!="summary"}
    jobs["parity"]=Task("mx_nrfast.py",("parity",),("timed",))
    jobs["summary"]=Task("mx_nrfast.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="timed":
        with accelerated():baseline.clocked(out)
    elif key=="parity":parity()
    elif key=="compare":baseline.compare()
    elif key=="summary":baseline.close(out)
    else:
        with deployment():baseline.rerun(int(key),out)
