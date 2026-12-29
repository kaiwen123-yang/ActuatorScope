"""Privileged feasibility bounds for pressure control. Not a deployable controller."""
import json
from dx_curvature import *

BOUND_ROOT=4017251
BOUND_N=96
BOUND_CH=2
def conditions(i):
    return C_DRIVER[i%4],C_MATERIALS[(i//4)%3]

def bounds(i,oracle,out):
    rows=[]
    for j in range(i,i+BOUND_CH):
        f,m=conditions(j)
        start=time.perf_counter()
        r,v,a,meta=study_quad(BOUND_ROOT,j,f,m,oracle)
        # Changes vanish before the terminal hand-back.
        assert np.max(abs(a[:,-8:]))==0. and np.max(abs(a))<=.001001
        rows.append(dict(real=r,actions=a,**v,margin=meta[0],
              convergence=np.array([int(c["success"])for c in meta[1:]]),seconds=time.perf_counter()-start))
        print(j,f,m,v["gain"],flush=True)
        plant.robot.cache_clear()
    pack0=pack(rows)
    assert np.isfinite(pack0["real"]).all()
    save(out/"results.npz",**pack0)
    result(dict(first=i,n=len(rows),oracle=oracle))

def join(out):
    table=[];details=[]
    for k in (0,1):
        files=[dict(np.load(dep(f"p{k}_{i}")/"results.npz"))for i in range(0,BOUND_N,BOUND_CH)]
        v={q:np.concatenate([r[q]for r in files])for q in files[0]}
        if not k:baseline=v["real"][:,:,0]
        else:np.testing.assert_array_equal(v["real"][:,:,0],baseline)
        x=v["real"]
        y=joint_contact(x,x[:,:,:1])
        measures={q:(w.any(1)if q in ("burden","over5")else w.all(1))for q,w in y.items()}
        for j,name in enumerate(KINDS_Q,1):
            for g in ("all",*C_DRIVER,*C_MATERIALS):
                idx=np.asarray([g=="all"or g in conditions(i)for i in range(BOUND_N)])
                a=x[idx,:,j];b=x[idx,:,0]
                row={q:int(t[idx,j].sum())for q,t in measures.items()}
                table.append(dict(future_noise=k,method=name,group=g,n=int(idx.sum()),
                      changed=int(np.sum(v["gain"][idx,j-1]>0.)),
                      **row,slide_gain_N=float((b-a)[:,:,1].mean()),complete_gain_N=float((b-a)[:,:,0].mean()),
                      xy_gain_mm=float((b-a)[:,:,2].mean()),peak_delta_N=float((a-b)[:,:,4].mean()),
                      joint_delta_N=float(((b-a)[:,:,1].mean(1)*measures["joint"][idx,j]).mean()),
                      nonzero_at_least_01N=int(np.sum(measures["joint"][idx,j]&((b-a)[:,:,1].min(1)>.01)))))
        details.append(dict(noise=k,median_seconds=np.median(v["seconds"]),
               zero_margin=int(sum(v["margin"]<=1e-8)),curved_solver_success=v["convergence"].sum(0).tolist()))
    export(out/"opportunity.csv",table)
    result(dict(root=BOUND_ROOT,n=BOUND_N,policies=KINDS_Q,conditions=details,observed=False,
                privileged="true dynamics and material; future disturbances explicitly separated"))

def plan():
    verify_graph("dxtouchscore",True)
    jobs={f"p{k}_{i}":Task("mx_dxopportunity.py",(i,k),files=QUADFILES)
          for i in range(0,BOUND_N,BOUND_CH)for k in (0,1)}
    jobs["summary"]=Task("mx_dxopportunity.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="summary":join(out)
    else:bounds(int(arg),int(sys.argv[2]),out)
