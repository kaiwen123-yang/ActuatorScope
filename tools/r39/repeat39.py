"""Reconstruct first requests from archived R38 decisions and R39 locked panels."""
from base39 import *
from choices39 import METHODS, CELLS, P, path, ctrl, same
from oracle39 import result
import closed38 as sim

if __name__=="__main__":
    audit=[]
    for tag,k in CELLS:
        oracle=load(result(tag,k),"delta")["delta"]
        for j,m in enumerate(METHODS):
            if m=="average":
                continue
            old=(same.path("M",m,tag,k)if m=="neural"else ctrl.path("direction",m,tag,k))
            r=read(old.with_suffix(".json"))
            assert sha(old)==r["sha" if m=="neural"else "passage"]
            a=load(old,"forecast","plans","decision")
            b=load(path(m,tag,k))
            p=b["plans"][:,1]
            d=b["delta"][:,1,:,:5]
            mask=np.max(d[:,:,1:],axis=2)<=sim.EPS
            ok=(d[:,:,0]>.01)&mask
            chosen=np.where(ok,d[:,:,0],0.).argmax(1)
            ix=np.arange(len(d))
            c=np.concatenate([oracle[:,:10],oracle[:,17+j*7:24+j*7]],1)
            gain=c[ix,chosen,0]
            risk=(c[ix,chosen,1:]>sim.EPS).any(1)
            audit.append(dict(tag=tag,program=k,model=m,n=len(d),
                maximum_abs_difference=float(np.max(abs(d-a["forecast"][:,0]))),
                different_index=int((chosen!=a["decision"][:,0,0]).sum()),
                different_plan=int((p[ix,chosen]!=a["plans"][:,0]).any(1).sum()),
                qualified_mrad=float(np.where(risk,0.,gain).mean())))
    report=P/"report"
    export(report/"decision_repeat.csv",audit)
    expected=table(report/"decision_cells.csv")
    for item in audit:
        match,=[r for r in expected if r["method"]==item["model"]and r["menu"]=="direction" and
                r["filter"]=="sample" and r["program"]==item["program"] and r["group"]==item["tag"][8:]]
        assert abs(float(match["qualified"])-item["qualified_mrad"])<1.e-11
    print(sum(a["n"]for a in audit),max(a["maximum_abs_difference"]for a in audit),
           sum(a["different_index"]for a in audit),sum(a["different_plan"]for a in audit))
