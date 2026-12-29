"""Unit and directional checks against the independently integrated, nonlinear execution plant."""
import json
from dx_fast import *

SEED=4012101
TESTS=128
BLOCK=4
def check(i,mode,shared):
    f=MODES[mode]
    d,o,s,past,e,eta=init(SEED,i,f,i%2,shared=shared)
    z,m=aligned(SEED,i,f)
    co=compile_geo(d)
    p,hist=replay_fast(d,z,m,co,True,5)
    plan=next_law(d)
    call=lambda a,job=0,tr=False:simulate(p,co[P:],next_law(d,a),1,hist["snap"],d["xyz"],job,refresh=5,trace=tr)
    run=call(ZERO8,48,True)
    no=call(ZERO8)
    np.testing.assert_allclose(run["score"],no["score"],atol=1e-11,rtol=1e-10)
    np.testing.assert_allclose(run["x"],no["x"],atol=1e-11,rtol=1e-10)
    def exact(a):
        v,cmd,_=issue(d,o,s,e,None,a)
        return costs(d,v),v[:-1],cmd
    truth,v,u=exact(ZERO8)
    tr=run["trace"]
    pred=run["score"]
    # Verify ordering/units independently of the window implementation.
    for j,w in enumerate(WINS):
        q=tr[50:(1+w)*50]
        r=np.r_[1e3*rms(np.linalg.norm(q[:,60:63]-d["xyz"][:50*w],axis=1)),
                rms(q[:,24:30],0),rms(q[:,42:48],0),q[:,48:60].max(0)]
        np.testing.assert_allclose(pred[j],r,atol=3e-12)
    seed=np.random.default_rng([SEED,i,519])
    v0=seed.uniform(-1.,1.,(8,6));v1=seed.uniform(-1.,1.,49)
    v1[SIZE[mode]:]=0.
    # Delay derivative is right-sided at discrete switches. Use fractional input in a separate check.
    v1[25:31]=0.
    def history(scale):
        return replay_fast(d,z+scale*v1,m,co,False,5)[1]["obs"]
    dh=(history(1e-5)-history(-1e-5))/2e-5
    dir_h=hist["H"]@v1
    scale=1.e-6
    fd=(call(scale*v0)["score"]-call(-scale*v0)["score"])/(2*scale)
    ref=(exact(scale*v0)[0]-exact(-scale*v0)[0])/(2*scale)
    ds=run["J"]@v0.ravel()
    def rel(a,b):return float(np.linalg.norm(a-b)/(np.linalg.norm(b)+1.e-10))
    def norm(a):return float(np.max(abs(a)))
    row=dict(mode=f,i=i,history=rel(dir_h/R,dh/R),history_q_mrad=1e3*norm(hist["x"][12:18]-s[0][12:18]),
             history_i_A=norm(hist["x"][24:30]-s[0][24:30]),
             terminal_q_mrad=1e3*norm(tr[:,12:18]-v[:,12:18]),i_A=norm(tr[:,24:30]-v[:,24:30]),
             tau_Nm=norm(tr[:,42:48]-v[:,32:38]),tip_mm=1e3*norm(tr[:,60:63]-v[:,44:47]),
             u_mrad=1e3*norm(run["U"]-u),task_mm=norm(pred[:,0]-truth[:,0]),
             current_A=norm((pred-truth)[:,np.r_[1:7,13:19]]),shaft_Nm=norm((pred-truth)[:,np.r_[7:13,19:25]]))
    for name,k in (("task",[0]),("rms",np.arange(1,13)),("peak",np.arange(13,25))):
        row[name+"_fd"]=rel(ds[:,k],fd[:,k]);row[name+"_ref"]=rel(ds[:,k],ref[:,k])
    assert np.isfinite(list(row.values())[1:]).all()
    # Confirm no earlier actuation under altered action and split-state propagation.
    change=call(v0*.002,0,True)
    np.testing.assert_array_equal(change["trace"][:50,:42],tr[:50,:42])
    cp=simulate(p,co[:P+1],schedule_open(d["u"]),P+1,refresh=5)
    np.testing.assert_allclose(cp["x"],tr[50,:42],atol=2e-10,rtol=1e-11)
    return row

def plan():
    verify_graph("dxgate",True)
    jobs={f"g{i}":Task("mx_dxfast.py",(i,),files=FASTFILES+(DIR/"dxgate/summary/done.json",))for i in range(0,TESTS,BLOCK)}
    jobs["summary"]=Task("mx_dxfast.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        obs=[r for k in json.loads(os.environ["MX_DEPS"])for r in json.loads((dep(k)/"result.json").read_text())["rows"]]
        assert len(obs)==TESTS*4
        table=[]
        for f in MODES+("all",):
            rows=[r for r in obs if f=="all"or f==r["mode"]]
            for k in rows[0]:
                if k in ("mode","i"):continue
                a=np.array([r[k]for r in rows])
                table.append(dict(family=f,metric=k,n=len(rows),median=np.median(a),p95=np.quantile(a,.95),max=a.max()))
        export(out/"test.csv",table)
        result(dict(seed=SEED,parents=TESTS,programs=MODES,refresh_ms=5,step_ms=.5,unseen=HELD,rows=len(obs)))
    else:
        obs=[]
        for i in range(int(sys.argv[1]),int(sys.argv[1])+BLOCK):
            shared=common(SEED,i,i%2)
            for m in range(len(MODES)):obs.append(check(i,m,shared))
            plant.robot.cache_clear()
        result(dict(rows=obs))
