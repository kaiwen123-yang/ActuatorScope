"""Score new magnitude experts against the same commands; keep locked risk replication untouched."""
from mx_ofhold import *
from of_router import *
from mx_ofcompare import obtain
FROZEN=H_FILES+RFILES+("mx_ofrouter.py","mx_ofhold.py",DIR/"ofrouter/summary/done.json",DIR/"ofhold/summary/done.json")
def create(k,out):
    setup(46300)
    d=load_future(k)if k in LOCK else obtain(k)
    a={"physics":physical(d)}
    old=predict_w(d,[read_net("drive",j)for j in WSEED])
    a["drive"]=old["amount"][...,1]
    recurrent=predict_w(d,[read_net("recurrent",j)for j in WSEED])
    a["recurrent"]=recurrent["amount"][...,1]
    for net in MIX:
        v=routed(d,[router_model(net,s)for s in ROUTE_SEEDS])
        a[net]=v["delta"]
        if net=="route":a["weights"]=v["weights"]
    if k in LOCK:
        b=np.load(verify(DIR/"ofhold"/k)/"pred.npz")
        np.testing.assert_array_equal(a["drive"],b["amount"][...,1])
    save(out/"values.npz",**a)
    result(dict(k=k,n=len(a["drive"])))
def plan():
    for g in ("ofhold","ofrouter"):verify_graph(g,True)
    jobs={k:Task("mx_ofroute.py",(k,),files=FROZEN)for k in (*LOCK,"m0","m1","m2")}
    jobs["summary"]=Task("mx_ofroute.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":result(dict(primary="route",models=MIX,new=list(LOCK.values())))
    else:create(sys.argv[1],Path(os.environ["MX_OUT"]))
