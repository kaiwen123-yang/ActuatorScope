from mx_typlan import FILES,DIR,Task,tag,verify,dep,result,export,Path,np,json,os,sys,POP,SPEC,POLICY,MECH,RULES
from ty_forecast import context,execute,plant
from ty_metrics import tables,describe
def run(r,i,p,group="dev",spec=SPEC):
    metrics=[];risk=[];future=[];gap=0.;truth=[]
    for j,(h,den,rep)in enumerate(spec):
        d,co=context(r,i,h,den,rep=rep,case=group)
        np.testing.assert_array_equal(p["obs"][j],d.obs)
        np.testing.assert_array_equal(p["cmd"][j],d.cmd)
        y,b,c=execute(r,i,h,den,rep,d,group)
        x=p["traces"][j]
        gap=max(gap,float(abs(x[:,:,:3,:,:6]-y[None,:,:3,:,:6]).max()))
        q,v=describe(x,p["loads"][j],y,b)
        metrics.append(q);risk.append(v);truth.append(c);future.append(y)
    assert gap<1.e-10
    plant.robot.cache_clear()
    return dict(metrics=np.stack(metrics),events=np.stack(risk),truth=np.stack(truth),future=np.stack(future)),dict(
                root=r,parent=i,gap=gap,calls=len(spec)*len(MECH)*len(POLICY))
def plan():
    f=FILES+(DIR/"typlan/summary/done.json",)
    v={tag(r,i):Task("mx_tygrade.py",(r,i),files=f+(DIR/"typlan"/tag(r,i)/"done.json",))for r,i in POP}
    v["summary"]=Task("mx_tygrade.py",("summary",),tuple(v));return v
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[];c=[];b=[]
        for r,i in POP:
            p=dep(tag(r,i));c.append(json.loads((p/"result.json").read_text()))
            with np.load(p/"record.npz")as f:
                a.append(f["metrics"].mean(0));b.append(f["events"].sum(0))
        for k,v in tables(np.stack(a),np.stack(b),POP).items():export(out/(k+".csv"),v)
        result(dict(n=len(a),calls=sum(t["calls"]for t in c),gap=max(t["gap"]for t in c)))
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(verify(DIR/"typlan"/tag(r,i))/"forecast.npz")as f:p=dict(f)
        y,c=run(r,i,p);np.savez(out/"record.npz",**y);result(c)
