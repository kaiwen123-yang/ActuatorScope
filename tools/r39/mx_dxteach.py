"""Analytical tangent teacher and subpeak verification. No candidate-dependent new evidence."""
import json
from mx_dxobs import groups,SPLIT,frame
from dx_bundle import *

ACTIONS=(2,3,4,5)
SEL=np.r_[0:24,27:39]
TF=BFILES+("mx_dxdata.py","mx_dxobs.py",DIR/"dxobs/summary/done.json",DIR/"dxdata/summary/done.json")
def output(g,source):
    return verify(DIR/source/g,False)

def get_rows(g):
    with np.load(output(g,"dxdata")/"packets.npz")as a:d=subset(a)
    with np.load(output(g,"dxobs")/"history.npz")as v:sol=dict(mode=v["mode"],theta=v["theta"])
    return d,sol

def samples(group,out):
    data,sol=get_rows(group)
    n=len(sol["theta"])
    examples=[]
    for i in range(n):
        d=frame(data,i)
        co=compile_geo(d)
        geo=Geometry(d["q"])
        j=int(sol["mode"][i]);z=sol["theta"][i]
        ys=[];Hs=[]
        for k in ACTIONS:
            y,Hm=response(d,co,z,j,d["changes"][k],fb=float(d["gain"][k]),geo=geo)
            ys.append(y);Hs.append(Hm)
        examples.append(dict(pred=np.asarray(ys,dtype="f"),H=np.asarray(Hs,dtype="f")))
        if i%32==31:print(group,i,flush=True)
    x=pack(examples)
    assert np.isfinite(x["H"]).all()and np.isfinite(x["pred"]).all()
    save(out/"simulation.npz",**x)
    result(dict(group=group,n=n,actions=ACTIONS))

def gate(first,out):
    seed=4012201
    tests=[]
    for i in range(first,first+8):
        f=MODES[i%4]
        d,o,s,past,e,eta=init(seed,i,f,i%2)
        z,m=aligned(seed,i,f)
        co=compile_geo(d)
        z[25:31]=.23
        p,w,_=branch(d,co,z,m)
        y,J,other=peak_bundle(d,co,p,w)
        r=simulate(p,co[P:],next_law(d),1,w,d["xyz"],48,refresh=5)
        np.testing.assert_allclose(r["score"],y,rtol=1e-11,atol=1e-11)
        np.testing.assert_allclose(r["J"],J,rtol=1e-11,atol=1e-11)
        for j,h in enumerate(WINS):
            peaks=other[:5*h]
            sel=peaks[:,:,0].argmax(0)
            np.testing.assert_allclose(peaks[sel,np.arange(12),0],y[j,13:],atol=1.e-10)
            np.testing.assert_allclose(peaks[sel,np.arange(12),1:],J[j,13:],atol=1.e-10)
        v=np.random.default_rng([seed,i,527]).uniform(-1.,1.,49)
        v[SIZE[m]:]=0.
        z[SIZE[m]:]=0.
        a,h=response(d,co,z,m,ZERO8)
        fd=(response(d,co,z+v*1.e-6,m,ZERO8)[0]-response(d,co,z-v*1.e-6,m,ZERO8)[0])/2.e-6
        rel=lambda s:float(np.linalg.norm(fd[:,s]-(h@v)[:,s])/(1.e-10+np.linalg.norm(fd[:,s])))
        tests.append([rel(slice(12)),rel(slice(12,24)),rel(slice(24,36))])
        plant.robot.cache_clear()
    result(dict(seed=seed,start=first,errors=tests))

def plan():
    for name in ("dxobs","dxdata"):verify_graph(name,True)
    tests={f"gate{i}":Task("mx_dxteach.py",("gate",i),files=TF)for i in range(0,64,8)}
    jobs=dict(tests)
    for k in ("train","tune"):
        for g in groups(k):jobs[g]=Task("mx_dxteach.py",(g,),tuple(tests),files=TF)
    jobs["summary"]=Task("mx_dxteach.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="gate":gate(int(sys.argv[2]),out)
    elif arg=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        errors=np.array([y for r in rows if "errors"in r for y in r["errors"]])
        result(dict(examples=sum(r["n"]for r in rows if "n"in r),actions=ACTIONS,coordinates=SEL.tolist(),
               tests=len(errors),median=np.median(errors,0).tolist(),p95=np.quantile(errors,.95,axis=0).tolist(),
               worst=errors.max(0).tolist(),regions=165))
    else:samples(arg,out)
