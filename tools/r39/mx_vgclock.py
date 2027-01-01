"""Actual D57 timer with an independent, score-only replay. No worker deadline for background research."""
from vd_run import *
from vg_live import TICKS,verify_case,ThreadPoolExecutor
from dx_contactctl import joint_contact
PANEL=[(r,i)for r,i in POP if i<16]
def plan():
    f=FILES+("vg_live.py","mx_vgclock.py","mx_core.py","mx_vcref.py","mx_vdmain.py",TOP/"experiments/r39/vg_timing.md",
        DIR/"vdmain/summary/done.json",DIR/"vcref/summary/done.json",
        *(DIR/g/tag(r,i)/"done.json"for g in ("vcref","vdmain")for r,i in PANEL))
    return {"clock":Task("mx_vgclock.py",files=f,cpu=22)}
def run(out):
    b=bank();warm=[];rows=[];detail=[];wires=[];masks=[];starts=[]
    perm=np.random.default_rng(70841).permutation(len(PANEL))
    with ThreadPoolExecutor(1)as high,ThreadPoolExecutor(18)as pool:
        for i in (0,1,13,25):
            r=4130012;s=sw_sample(r,i)
            y,u,c,d,_=verify_case(s,r,i,b,high,pool,False)
            v=execute(s,r,i,b,0,0,2,times=TICKS)
            diff=float(max(abs(v["u"]-u).max(),abs(v["y"]-y).max()))
            assert diff<1.e-8,diff
            warm.append(dict(**d,parity=diff));plant.robot.cache_clear()
        for ix in perm:
            r,i=PANEL[ix];s=sw_sample(r,i)
            y,u,c,d,a=verify_case(s,r,i,b,high,pool,True)
            # Offline output becomes visible only after execution and replay.
            with np.load(verify(DIR/"vcref"/tag(r,i))/"scores.npz")as f:base=f["y"][:,:,0]
            with np.load(verify(DIR/"vdmain"/tag(r,i))/"live.npz")as f:
                old=f["y"][:,:,0];unlimited=f["wire"][0,0,0]
            q=joint_contact(y,base[0,0]);z=joint_contact(old,base)
            err=float(abs(u-unlimited).max())
            if d["ready"]==3 and not d["misses"]:assert err<1.e-7,err
            rows.append(dict(**d,task=int(q["task"]),full=int(q["joint"]),high=int(q["over5"]),
                slide_mN=float((base[0,0,1]-y[1])*1000.),offline=int(z["joint"][0,0]),all12=int(z["joint"].all()),
                abs_umrad=err*1.e6))
            detail.extend(c);wires.append(u);masks.append(a["miss"])
            starts.append(np.stack([np.pad(a["accepted"][k],((k+1,0),(0,0)))if k in a["accepted"]else np.zeros((64,6))for k in TICKS]))
            print(len(rows),r,i,d["ready"],d["misses"],flush=True)
            plant.robot.cache_clear()
    np.savez(out/"record.npz",wire=wires,miss=masks,accepted=starts)
    export(out/"warm.csv",warm);export(out/"cases.csv",rows);export(out/"decisions.csv",detail)
    result(dict(n=len(rows),plans=len(detail),ticks=64*len(rows),ready=sum(v["ready"]for v in rows),miss=sum(v["misses"]for v in rows),
        completed=sum(v["ready"]==3 for v in rows),gap=max(v["gap"]for v in rows),parity=max(v["parity"]for v in warm)))
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
