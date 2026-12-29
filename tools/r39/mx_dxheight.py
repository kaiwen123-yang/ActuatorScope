"""Quantify physical sizes of irreversible peak overruns without changing the pass condition.
Class labels are measured during the prefix; the reference's completed future is for retrospective scoring only.
"""
from mx_dxprefixbarrier import *
HEIGHT_FILES=PB_FILES+("mx_dxprefixbarrier.py",DIR/"dxprefixbarrier/summary/done.json")
HEIGHT_PAIRS=(("reserved","local"),("reserved","positive"),("pulse","reserved"),("local","positive"),("positive","local"))
HEIGHT_TIMES=(700,950,1000,1050,1100,1250,1350)

def inspect_heights(out):
    batches=[dict(np.load(verify(DIR/f"dxprefixbarrier/p{i}",False)/"prefix.npz"))for i in range(0,PB_N,PB_B)]
    join=lambda key:np.concatenate([u[key]for u in batches])
    full=join("actual");hist=join("prefix");labels=join("labels")
    sizes=[];axes=[];times=[];skill=[]
    for a,b in HEIGHT_PAIRS:
        j,k=PB_NAMES.index(a),PB_NAMES.index(b)
        ref=full[:,k,:,:,:40];trace=hist[:,j]
        blocked=block_state(trace,ref).any(2)
        correct=(labels[:,j]==np.arange(3)[None,:,None]).all(2)
        bad=blocked[...,25,0]
        for group,z in (("unchanged",np.arange(3)==0),("up_or_down",np.arange(3)>0),("all",np.ones(3,bool))):
            skill.append(dict(prefix=a,reference=b,group=group,n=PB_N,conditions=int(z.sum()*PB_N),
                      correct=int(correct[:,z].sum()),blocked=int(bad[:,z].sum()),
                      correct_blocked=int((correct[:,z]&bad[:,z]).sum()),
                      correct_open=int((correct[:,z]&~bad[:,z]).sum())))
        for tick in HEIGHT_TIMES:
            y=trace[:,:,:,tick//50]
            d=y-ref
            current=d[...,28:34].max((2,3))
            torque=d[...,34:40].max((2,3))
            factor=y[...,28:40]/np.maximum(ref[...,28:40],1.e-12)-1.
            over=(d[...,28:40]>PB_EPS)
            high=(over&(d[...,28:40]>.05*ref[...,28:40]+PB_EPS)).any((2,3))
            at=blocked[...,tick//50,0]
            fields=dict(prefix=a,reference=b,ms=tick,n=PB_N,conditions=PB_N*3)
            times.append(dict(**fields,locked=int(at.sum()),all_modes_locked=int(at.all(1).sum()),
                 any_mode_locked=int(at.any(1).sum()),peak_over5=int(high.sum()),
                 largest_increase_ratio=max(0.,float(factor.max()))))
            for metric,z,off in (("current_A",current,28),("shaft_Nm",torque,34)):
                increase=z[z>PB_EPS];ratio=factor[...,off-28:off-22].max((2,3))
                sizes.append(dict(**fields,metric=metric,positive=len(increase),max=max(0.,float(z.max())),
                     median_positive=float(np.median(increase))if len(increase)else "",
                     p95_positive=float(np.quantile(increase,.95))if len(increase)else "",
                     at_most_0_0001=int(((z>PB_EPS)&(z<=1.e-4)).sum()),
                     above_0_001=int((z>.001).sum()),above_0_01=int((z>.01).sum()),
                     above_1pct=int(((z>PB_EPS)&(ratio>.01)).sum())))
                if tick!=1250:continue
                for i in range(6):
                    val=d[...,off+i].max(2)
                    err=val[val>PB_EPS]
                    axes.append(dict(**fields,metric=metric,axis=i+1,positive=len(err),
                         median_positive=float(np.median(err))if len(err)else "",
                         peak=max(.0,float(val.max())),above_0_001=int((val>.001).sum()),
                         median_full_reference=float(np.median(ref[...,off+i]))))
    for k,rows in (("timing",times),("sizes",sizes),("axes",axes),("classification",skill)):
        export(out/(k+".csv"),rows)
    result(dict(seed=PB_SEED,n=PB_N,case_count=len(HEIGHT_PAIRS),times_ms=HEIGHT_TIMES,tolerance=PB_EPS))

def plan():
    verify_graph("dxprefixbarrier",True)
    return {"summary":Task("mx_dxheight.py",("summary",),files=HEIGHT_FILES)}
if __name__=="__main__":inspect_heights(Path(os.environ["MX_OUT"]))
