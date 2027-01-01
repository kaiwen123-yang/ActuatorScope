"""Transfer full rejected-action training without changing search controls or actuator identity."""
import mx_ueplan as source
from mx_ueplan import *
from mx_ukfit import trained,SEEDS,key
from mx_yadirect import bound
from mx_ugsolve import F as FOLD
FM=FOLD+("mx_umplan.py","mx_ukfit.py","mx_ukall.py",TOP/"experiments/r39/um_transfer.md",
     DIR/"ukfit/summary/done.json",*(DIR/"ukfit"/key("complete",s)/"done.json"for s in SEEDS))
def run_full(r,i):
    with np.load(verify(DIR/"ueplan"/tag(r,i))/"plan.npz")as f:original=dict(f)
    b=setup_models()
    b[-1]["mixed"]=trained("complete")
    s=sw_sample(r,i);rows=[];check=0.;memo={}
    for k in range(12):
        h=k//4;den=(2,4)[k%2]
        data,memo[h,den]=assemble(s,r,i,b,h,k%4//2,den,memo.get((h,den)))
        for f in ("wire","prefix","remaining","limit","stats","count"):
            check=max(check,float(abs(original[f][k]-data[f]).max()))
        J=[NAMES.index(q)for q in ("late","rolling","native","learned_selected","expanded")]
        check=max(check,float(abs(data["moves"][J]-original["moves"][k,J]).max()))
        j=NAMES.index("dual")
        rows.append(dict(move=data["moves"][j],role=data["role"][j]))
    plant.robot.cache_clear()
    assert check<1.e-8,check
    return {k:np.stack([q[k]for q in rows])for k in rows[0]},check
def plan():
    q={tag(r,i):Task("mx_umplan.py",(r,i),files=FM+(DIR/"ueplan"/tag(r,i)/"done.json",))for r,i in POP}
    q["summary"]=Task("mx_umplan.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(rows),check=max(q["check"]for q in rows)))
    else:
        r,i=map(int,sys.argv[1:]);d,v=run_full(r,i)
        np.savez(out/"full.npz",**d);result(dict(r=r,i=i,check=v))
