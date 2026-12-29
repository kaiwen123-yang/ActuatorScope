"""Where does the derivative of the peak fail? Post-hoc inspection only."""
import json
from mx_dxfast import *

def diagnose(i,f):
    d,o,s,past,e,eta=init(SEED,i,f,i%2)
    z,m=aligned(SEED,i,f)
    co=compile_geo(d);p,st=replay_fast(d,z,m,co,True,5)
    def quick(a):
        y=simulate(p,co[P:],next_law(d,a),1,st["snap"],d["xyz"],48,refresh=5,trace=True)
        return y["score"][:,13:],y["trace"][50:,48:60],y["J"][:,13:]
    def real(a):
        v,_,_=issue(d,o,s,e,None,a)
        return costs(d,v)[:,13:],v[50:-1,59:71],None
    v0=np.random.default_rng([SEED,i,519]).uniform(-1.,1.,(8,6))
    a=quick(ZERO8);r=real(ZERO8)
    dir0=a[2]@v0.ravel()
    obs=[]
    for dx in (1.e-5,1.e-6,1.e-7):
        ap,an=quick(dx*v0),quick(-dx*v0)
        rp,rn=real(dx*v0),real(-dx*v0)
        fd=(ap[0]-an[0])/(2*dx)
        ref=(rp[0]-rn[0])/(2*dx)
        j,k=np.unravel_index(abs(dir0-ref).argmax(),ref.shape)
        def peak(v):return int(v[1][:WINS[j]*50,k].argmax())
        obs.append(dict(parent=i,program=f,step_rad=dx,window_ms=50*WINS[j],axis=int(k%6+1),
            unit=("A" if k<6 else "Nm"),tangent=dir0[j,k],fd_local=fd[j,k],fd_original=ref[j,k],
            local_peak_ms=peak(a),original_peak_ms=peak(r),local_minus_ms=peak(an),local_plus_ms=peak(ap),
            original_minus_ms=peak(rn),original_plus_ms=peak(rp)))
    return obs

def plan():
    verify_graph("dxfast",True)
    return {"summary":Task("mx_dxpeaks.py",files=FASTFILES+("mx_dxfast.py",DIR/"dxfast/summary/done.json"))}

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    rows=[r for i in range(0,TESTS,BLOCK)for r in json.loads((verify(DIR/"dxfast"/f"g{i}")/"result.json").read_text())["rows"]]
    highest=sorted(rows,key=lambda r:-r["peak_ref"])[:6]
    cases=[item for row in highest for item in diagnose(row["i"],row["mode"])]
    export(out/"peaks.csv",cases)
    result(dict(cases=6,steps=3,source="largest relative reference errors",origin_ms=LIVE))
