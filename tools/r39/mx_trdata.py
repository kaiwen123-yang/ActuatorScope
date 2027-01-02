"""Teacher-only extraction of flexible transmission states from the existing true simulator."""
from tl_plant import TASKS,STEPS,LENGTH,pack,material,noise,play,law,plant,np,hidden_profile
from mx_toshift import moved
from mx_yadirect import bound
from mx_flow import DIR,TOP,Task,verify,dep,result
from mx_tlroll import FILES as MOTION
from qx_stats import export
from pathlib import Path
import os,sys,json
GROUPS={"fit":((4910011,1536),),"cal":((4910021,192),),"dev":((4910031,192),(4910032,192))}
BS=4
FILES=MOTION+("mx_toshift.py","mx_tlroll.py","mx_yadirect.py","mx_trdata.py","tl_plant.py",
        DIR/"tograde/summary/done.json",TOP/"experiments/r39/tr_design.md")
def chunks(s):return [(r,i)for r,n in GROUPS[s]for i in range(0,n,BS)]
def name(r,i):return "g%d_%d"%(r,i)
def parts():return [(s,r,i)for s in GROUPS for r,i in chunks(s)]
def example(s,r,i,j,h,dose,shift):
    task=TASKS[j]
    tr,f,g=material(r,i,task,h,s)
    if shift:tr,_=moved(tr,r,i)
    rng=np.random.default_rng([r,i,j,89852])
    scale=rng.uniform(.85,2.05)if shift else 1.
    def instrument(*args,**kw):return scale*noise(*args,**kw)
    sample=bound(play,noise=instrument)
    d,y,clips=sample(tr,f,g,r,i,dose,raw=True)
    n=LENGTH[j];u=y[::50]
    program,_=hidden_profile(r,i,f)
    assert (program[4]>0.).all()
    drag=program[3];memory=u[:,81:87]
    friction=drag*memory
    relative=u[:,:6]-u[:,12:18]
    slip=u[:,6:12]-u[:,18:24]
    viscous=plant.D*(1.+tr.delta[1])
    spring=plant.K*relative+viscous*slip
    shaft=u[:,32:38]
    check=float(abs(shaft-spring).max())
    assert check<1.e-11
    acceleration=(plant.KT*u[:,24:30]-plant.BA*u[:,6:12]-friction-shaft)/plant.JROT
    rotor=plant.KT*u[:,24:30]-plant.BA*u[:,6:12]-friction-plant.JROT*acceleration
    assert abs(rotor-shaft).max()<1.e-12
    # Finite differences are a numerical diagnostic, including switching transients.
    ix=np.arange(50,len(y),50)
    da=(y[ix+1,6:12]-y[ix-1,6:12])/.002
    fd=((da-acceleration[1:])*plant.JROT)
    square=np.square(fd).sum();count=fd.size
    higher=abs(fd).max()
    # Names and units are defined in tr_design.md. These coordinates never go to online code.
    z=np.column_stack((relative,slip,acceleration,friction,memory,u[:,24:30],
                       np.broadcast_to(viscous,(n,6)),u[:,75:81]-u[:,12:18]))
    assert z.shape==(n,48)and np.isfinite(z).all()
    values={k:d[k]for k in ("x","prior","physics","y")}
    values["inner"]=np.pad(z,((0,STEPS-n),(0,0)))
    return values,np.array([check,square,count,higher])
def unit(s,r,i):
    allq=[];test=[]
    for j,k in enumerate(TASKS):
        changes=[]
        for shift in (False,True):
            h=[]
            for sign in (0,1):
                a=[]
                for dose in (0.,.0016*(1. if (i//4+j)%2 else -1.)):
                    z,info=example(s,r,i,j,sign,dose,shift);a.append(z);test.append(info)
                x=pack(a)
                np.testing.assert_array_equal(x["x"][0,:4],x["x"][1,:4])
                h.append(x)
            g=pack(h)
            np.testing.assert_array_equal(g["x"][0,:,:3],g["x"][1,:,:3])
            changes.append(g)
        allq.append(pack(changes))
    plant.robot.cache_clear()
    return {k:v.astype("f")for k,v in pack(allq).items()},np.stack(test)
def run(s,r,j,out):
    data=[];checks=[]
    for i in range(j,j+BS):
        d,a=unit(s,r,i);data.append(d);checks.append(a)
    v=pack(data);assert v["x"].shape==(BS,4,2,2,2,76,98)
    np.savez(out/"internal.npz",**v)
    a=np.concatenate(checks)
    result(dict(n=BS,split=s,r=r,j=j,episodes=len(a),exact=a[:,0].max(),squared=a[:,1].sum(),points=int(a[:,2].sum()),
                max_fd=a[:,3].max()))
def plan():
    v={name(r,j):Task("mx_trdata.py",(s,r,j),files=FILES)for s,r,j in parts()}
    v["summary"]=Task("mx_trdata.py",("summary",),tuple(v))
    return v
def grade(out):
    rows=[]
    for s in GROUPS:
        a=[json.loads((dep(name(r,j))/"result.json").read_text()) for r,j in chunks(s)]
        n=sum(q["points"]for q in a)
        rows.append(dict(split=s,n=sum(q["n"]for q in a),episodes=sum(q["episodes"]for q in a),points=n,
                       max_shaft_Nm=max(q["exact"]for q in a),fd_rms_mNm=1.e3*np.sqrt(sum(q["squared"]for q in a)/n),
                       fd_peak_mNm=1.e3*max(q["max_fd"]for q in a)))
    export(out/"audit.csv",rows)
    result(dict(parents=sum(q["n"]for q in rows),episodes=sum(q["episodes"]for q in rows),parts=len(parts())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),out)
