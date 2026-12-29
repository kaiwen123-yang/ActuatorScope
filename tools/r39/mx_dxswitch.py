"""Calibrate the information intervention. The four additional packets cannot change any command before 1250 ms."""
from dx_switch import *

def switch_tasks(part):
    return [part+str(i)for i in range(0,SW_COUNT[part],SW_WIDTH)]
def batch_switch(part,first,out):
    setup(41900);models=load_live_bs()
    z=[]
    for i in range(first,first+SW_WIDTH):
        z.append(collect_switch(sw_sample(SW_TRAIN if part=="fit"else SW_DEV,i),models))
        print(i,flush=True)
    v=np.stack(z)
    assert v.shape==(SW_WIDTH,2,3,9,56)and np.isfinite(v).all()
    save(out/"bank.npz",history=v)
    result(dict(first=first,n=len(v),part=part))
def calibrate_switch(out):
    training=np.concatenate([np.load(dep(k)/"bank.npz")["history"]for k in switch_tasks("fit")])
    methods={}
    for which in SW_FEATURES:
        for count in (1,2,4):
            fit=learn_sensor(training,which,count)
            for key,t in zip(("center","scale","coeff"),fit):
                methods[which+str(count)+key]=t
    save(out/"models.npz",**methods)
    result(dict(root=SW_TRAIN,n=len(training),types=SW_FEATURES,penalty=.1,primary="hybrid4"))

def load_switch(path,which="hybrid",count=4):
    with np.load(path/"models.npz")as a:
        return tuple(a[which+str(count)+key]for key in ("center","scale","coeff"))
def summary_switch(out):
    test=np.concatenate([np.load(dep(k)/"bank.npz")["history"]for k in switch_tasks("test")])
    means=[];tests=[];confusion=[];measures={}
    for which in SW_FEATURES:
        for count in (1,2,4):
            w=load_switch(dep("fit_model"),which,count)
            chosen=select_shift(test,w,which,count)
            predicted=chosen==np.arange(3)
            for i,treatment in enumerate(SW_PROFILES):
                z=predicted[:,i]
                v=chosen[:,i]
                report=dict(features=which,count=count,last_ms=1000+50*count,treatment=treatment,n=len(z))
                means.append(dict(**report,total=int(z.size),correct=int(z.sum()),accurate=float(z.mean()),
                            all_three=int(z.all(1).sum()),false_alarm=int((v[:,0]!=0).sum())))
                for origin,real in enumerate(JOINT_STATES):
                    confusion.append(dict(**report,real=real,**dict(zip(JOINT_STATES,np.bincount(v[:,origin],minlength=3).tolist()))))
                measures[which,count,i]=z.mean(1)
            tests.append((dict(feature=which,k=count,contrast="pulse_minus_natural"),measures[which,count,1]-measures[which,count,0]))
    for a in (0,1):
        for b,n in (("current",4),("gain",4),("hybrid",1),("hybrid",2)):
            tests.append((dict(feature="hybrid",k=4,contrast=SW_PROFILES[a]+"_minus_"+b+str(n)),measures["hybrid",4,a]-measures[b,n,a]))
    pairs=[]
    for key,d in tests:
        h=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**key,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h))
    export(out/"accuracy.csv",means);export(out/"matrix.csv",confusion);export(out/"pairs.csv",pairs)
    result(dict(train=SW_TRAIN,check=SW_DEV,n=SW_COUNT,cells=6,exposures=6*sum(SW_COUNT.values()),pulse_N=SW_DOSAGE,tests=len(tests)))

def plan():
    verify_graph("dxjointmodel",True)
    q={name:Task("mx_dxswitch.py",(k,int(name[len(k):])),files=SW_FILES)for k in SW_COUNT for name in switch_tasks(k)}
    q["fit_model"]=Task("mx_dxswitch.py",("fit_model",),tuple(switch_tasks("fit")))
    q["summary"]=Task("mx_dxswitch.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":summary_switch(out)
    elif k=="fit_model":calibrate_switch(out)
    else:batch_switch(k,int(sys.argv[2]),out)
