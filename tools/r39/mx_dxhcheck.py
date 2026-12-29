"""Check numerical effects of the one-packet constraint at three distinct editable boundaries."""
from dx_interval import *
HC_SEED=4019101
HC_N=36
HC_FIELDS=("nominal_wire_rad","control_gap_rad","press_gap_N","task_raw_gap","other_raw_gap",
           "metric_relative","burden_relative","pressure_series_relative",
           "position_series_relative","load_series_relative","tangent_ms")
def plan():
    for k in ("dxcache","dxduocontrol","dxpress"):verify_graph(k,True)
    h=INTERVAL_FILES+(DIR/"dxduocontrol/summary/done.json",DIR/"dxpress/summary/done.json")
    jobs={f"b{k}":Task("mx_dxhcheck.py",(k,),files=h)for k in STARTS}
    jobs["summary"]=Task("mx_dxhcheck.py",("summary",),tuple(jobs))
    return jobs
def work(k,out):
    data=[]
    horizon_fn(k)
    for j in range(HC_N):
        data.append(validate_h(HC_SEED,j,k));plant.robot.cache_clear()
        print(j,flush=True)
    v=np.stack(data);assert np.isfinite(v).all()
    save(out/"diff.npz",y=v)
    result(dict(start=k,n=len(v)))
def finish(out):
    rows=[]
    for k in STARTS:
        v=np.load(dep(f"b{k}")/"diff.npz")["y"]
        assert np.max(v[:,0])<1.e-10 and np.max(v[:,1])<.005
        for j,title in enumerate(HC_FIELDS):
            rows.append(dict(first_ms=50*k,n=len(v),metric=title,median=np.median(v[:,j]),
                        p95=np.quantile(v[:,j],.95),maximum=v[:,j].max()))
    export(out/"validation.csv",rows)
    result(dict(seed=HC_SEED,n=HC_N,slots=STARTS,settings=BASE_GAINS,activation="delayed"))
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":finish(out)
    else:work(int(op),out)
