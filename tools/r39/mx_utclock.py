"""Timing of the new synchronous update; the first action solver is deliberately excluded."""
from mx_ujrun import *
from ut_worker import make,episode,load_control,weigh
from dx_contactctl import joint_contact
PANEL=[(r,i)for r,i in POP if i<32]
def plan():
    f=J+("mx_utclock.py","ut_worker.py","vk_worker.py","vg_live.py","mx_ujref.py",TOP/"experiments/r39/ut_clock.md",
        DIR/"ujgrade/summary/done.json",*(DIR/g/tag(r,i)/"done.json"for g in ("ujrun","ujref")for r,i in PANEL),
        *(DIR/"ujbase"/group(r,i)/"done.json"for r,i in tuple(POP[:2])+tuple(PANEL)))
    return {"clock":Task("mx_utclock.py",files=f,cpu=4)}
def run(out):
    m=load_control(["fuse"]);w=weigh()[0][0];rows=[];warm=[];wire=[];miss=[]
    order=[*POP[:2],*[PANEL[j]for j in np.random.default_rng(74109).permutation(len(PANEL))]]
    with make()as worker:
        for l,(r,i)in enumerate(order):
            s=sw_sample(r,i);d=read(r,i)
            y,a,q,rec=episode(s,r,i,d,m,w,worker,timed=l>=2)
            yp,ap=episode(s,r,i,d,m,w,worker,False,rec)
            gap=max(abs(y-yp).max(),abs(a-ap).max())
            assert gap<1.e-8
            with np.load(verify(DIR/"ujref"/tag(r,i))/"scores.npz")as z:base=z["y"][0,0,0];original=z["y"][0,0,5]
            with np.load(verify(DIR/"ujrun"/tag(r,i))/"actual.npz")as z:ref=z["scores"][0,1];scheduled=z["commands"][0,1];selected=z["plans"][0,1]
            diff=abs(rec["target"]-selected).max()
            lead=abs(a[:25]-d["cmd"][0]).max()
            if not q["miss"]:
                assert lead<1.e-9 and diff<1.e-7
                if q["ready"]:assert abs(a-scheduled).max()<1.e-7
                else:assert abs(y-original).max()<1.e-7
            u=joint_contact(y,base)
            take=dict(**q,task=int(u["task"]),full=int(u["joint"]),high=int(u["over5"]),gain_mN=1000*(base[1]-y[1]),
               previous=int(joint_contact(original,base)["joint"]),offline=int(joint_contact(ref,base)["joint"]),
               initial_delta=lead,plan_delta=diff,replay_gap=gap)
            if l<2:warm.append(take)
            else:
                rows.append(take);wire.append(a);miss.append(rec["miss"])
                print(len(rows),q["ready"],q["miss"],q["plan_ms"],flush=True)
            plant.robot.cache_clear()
    export(out/"warm.csv",warm);export(out/"timing.csv",rows)
    np.savez(out/"records.npz",wire=wire,miss=miss)
    result(dict(n=len(rows),ticks=64*len(rows),ready=sum(q["ready"]for q in rows),miss=sum(q["miss"]for q in rows),gap=max(q["replay_gap"]for q in rows)))
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
