"""Fresh nonlinear reintegration on calibration hardware drawn only in simulation."""
from mx_tdbfit import F,KINDS,models,weights,seed,TOP,DIR,Task,verify,dep,result,export,Path,np,json,os,sys,correct
from tda_tangent import (prior,context,network,commands,real,UNITS,WEIGHT,prediction,plant)
from mx_tda import SPLITS
GRID=(.25,.50,1.)
LABELS=("angle_mrad","current_mA","speed_mrad_s","shaft_mNm","load_N","peak_mA","peak_mNm","normalized")
TYPE=("level","action","interaction")
METHODS=("initial",*(k+"_"+str(int(r*100)) for k in KINDS for r in GRID))
ROOT,N=SPLITS["cal"];GROUP=8
INPUTS=F+("mx_tdbfit.py","mx_tdc.py",TOP/"experiments/r39/tdc_eval.md",DIR/"tdbfit/summary/done.json",
         *(p/"done.json"for k in KINDS for p in weights(k)))
def machines():
    return network(),{k:models(k)for k in KINDS}
def versions(base,x,nets):
    outputs=[base.copy()]
    for m in KINDS:
        for a in GRID:outputs.append(correct(nets[m],x,base,a))
    return np.stack(outputs)
def modes(err):
    change=err[:,:,1:]-err[:,:,:1]
    interaction=change[:,1:2]-change[:,0:1]
    return err,change,interaction
def measures(a):
    absolute=np.abs(a)
    vals=[]
    for l,r,scale in ((0,6,1000.),(6,12,1000.),(12,18,1000.),(18,24,1000.),(24,25,1.),(25,31,1000.),(31,37,1000.)):
        vals.append(absolute[...,l:r].reshape(len(a),-1).mean(1)*scale)
    loss=np.sqrt(((a*WEIGHT/UNITS)**2).mean(tuple(range(2,a.ndim)))+1.e-4).mean(1)
    return np.stack([*vals,loss],1)
def metrics(err):
    out=np.stack([measures(v) for v in modes(err)],1)
    loss=out[:,:,-1]@np.array([1.,2.5,1.5])
    assert np.isfinite(out).all()and np.isfinite(loss).all()
    return out,loss
def prepare(r,i,group,nets,fn=versions):
    bank,heads=nets;z=[];inputs=[];geometry=[];wires=[]
    for h in (0,1):
        d,co=context(r,i,h,2,case=group,cut=10)
        base,x=prior(d,co,bank);inputs.append(x)
        z.append(fn(base,x,heads))
        geometry.append((d,co))
        wires.append(commands(d,r,i))
    forecast=[]
    for h,(d,co)in enumerate(geometry):
        forecast.append(np.array([[prediction(d,co,p,u,False)for u in wires[h]]for p in z[h]]))
    return geometry,np.stack(wires),np.stack(forecast,1),np.stack(z,1)
def truth(r,i,group,geos,wires):
    y=[];peak=0.
    for h,(d,co)in enumerate(geos):
        rows=[]
        for u in wires[h]:
            a,e,x=real(r,i,h,group,d,u)
            peak=max(peak,e);rows.append(a)
        y.append(rows)
    return np.stack(y),peak
def run(i,n=GROUP):
    nets=machines()
    values=[];loss=[];gap=0.
    for j in range(i,i+n):
        g,w,x,z=prepare(ROOT,j,"cal",nets)
        y,p=truth(ROOT,j,"cal",g,w)
        d,l=metrics(x-y)
        values.append(d);loss.append(l);gap=max(gap,p)
    plant.robot.cache_clear()
    return dict(measured=np.stack(values),loss=np.stack(loss)),dict(start=i,n=n,impulse_N=gap)
def tag(i):return "c"+str(i)
def plan():
    v={tag(i):Task("mx_tdc.py",(i,),files=INPUTS)for i in range(0,N,GROUP)}
    v["summary"]=Task("mx_tdc.py",("summary",),tuple(v));return v
def collect(out):
    a=[];x=[]
    for i in range(0,N,GROUP):
        with np.load(dep(tag(i))/"cal.npz")as f:a.append(f["measured"]);x.append(f["loss"])
    p=np.concatenate(a);v=np.concatenate(x)
    assert p.shape==(N,len(METHODS),3,8)
    losses=v.mean(0);m=p.mean(0)
    rates=(0.,*GRID)
    # Fix one common scalar with the main transfer head. Keep the unshrunk outputs as explicit diagnostics.
    choice=int(np.argmin(losses[:len(rates)]))
    rows=[]
    for i,k in enumerate(METHODS):
        for j,t in enumerate(TYPE):
            rows.append(dict(model=k,n=N,kind=t,score=losses[i],**dict(zip(LABELS,m[i,j]))))
    initial=float(losses[0])
    export(out/"metrics.csv",rows)
    result(dict(n=N,cases=6*N,virtual=6*N*len(METHODS),selected=rates[choice],baseline=initial,best=float(losses[choice])))
if __name__=="__main__":
    seed(97011);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":collect(out)
    else:
        a,c=run(int(sys.argv[1]));np.savez(out/"cal.npz",**a);result(c)
