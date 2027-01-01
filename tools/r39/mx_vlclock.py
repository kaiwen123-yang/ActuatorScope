"""One finite update at k=1; two at the later cuts. The issued records always include missed deadlines."""
from mx_vgclock import *
from mx_yadirect import bound
from vd_live import update
import vk_worker as wk
import vg_live
def first_round(ctx,obs,k,d):
    ctx.geom=wk.Geometry(ctx.q0);vg_live.thread.pool=wk.executor
    z,stats,c=wk.solve(ctx,obs,None,k,wk.nets,"paired",d,True,1 if k==1 else 2)
    return z,wk.perf_counter(),c
class Planner(wk.Planner):
    submit=bound(wk.Planner.submit,forecast=first_round)
def serial_update(a,obs,issued,k,nets,mode,seed,pose,rounds):
    v,t,n=update(a,obs,issued,k,nets,mode,seed,pose,1 if k==1 else 2)
    return v,np.pad(t,((0,2-len(t)),(0,0))),n
serial=bound(execute,update=serial_update)
def plan():
    f=__import__("mx_vkclock").plan()["clock"].files+("mx_vkclock.py","mx_vlclock.py",
      TOP/"experiments/r39/vl_schedule.md",DIR/"vkclock/clock/done.json")
    return {"clock":Task("mx_vlclock.py",files=f,cpu=22)}
def measure(out):
    b=bank();warm=[];records=[];rows=[];steps=[];traces=[]
    order=[(4130012,i)for i in (0,1,13,25)]+[PANEL[i]for i in np.random.default_rng(70841).permutation(len(PANEL))]
    with Planner()as high:
        for j,(r,i) in enumerate(order):
            s=sw_sample(r,i);timed=j>=4
            y,u,t,d,z=wk.verify_case(s,r,i,b,high,None,timed)
            v=serial(s,r,i,b,0,0,2,times=TICKS)
            err=float(abs(v["u"]-u).max());gap=float(abs(y-v["y"]).max())
            if d["ready"]==3 and not d["misses"]:assert max(err,gap)<1.e-7
            if not timed:
                warm.append(dict(**d,parity=max(err,gap)));plant.robot.cache_clear();continue
            with np.load(verify(DIR/"vcref"/tag(r,i))/"scores.npz")as f:base=f["y"][0,0,0]
            q=joint_contact(y,base);alt=joint_contact(v["y"],base)
            rows.append(dict(**d,task=int(q["task"]),full=int(q["joint"]),high=int(q["over5"]),slide_mN=(base[1]-y[1])*1.e3,
              offline=int(alt["joint"]),offline_high=int(alt["over5"]),abs_umrad=err*1.e6))
            records.extend(t);steps.append(z["miss"]);traces.append(u)
            print(len(rows),r,i,d["ready"],d["misses"],flush=True)
            plant.robot.cache_clear()
    export(out/"warm.csv",warm);export(out/"cases.csv",rows);export(out/"decisions.csv",records)
    np.savez(out/"record.npz",wire=traces,miss=steps)
    result(dict(n=len(rows),plans=len(records),ticks=64*len(rows),ready=sum(v["ready"]for v in rows),miss=sum(v["misses"]for v in rows),
        completed=sum(v["ready"]==3 for v in rows),gap=max(v["gap"]for v in rows),parity=max(v["parity"]for v in warm)))
if __name__=="__main__":measure(Path(os.environ["MX_OUT"]))
