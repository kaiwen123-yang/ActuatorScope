"""Separate instantaneous force, velocity and torque from the next committed interval averages."""
from mx_woread import R,MODES,KINDS,DIR,Task,verify,result,np,Path,export,os
from mx_wopackets import labels,chunks
from wa_metrics import comparison
F=R+("mx_wograde.py","wa_metrics.py","mx_woread.py",DIR/"woread/summary/done.json",
   *tuple(DIR/"woread"/k/"done.json"for k in MODES),*tuple(DIR/"kvworld"/t/"done.json"for t in chunks("check")))
ITEMS=(("force_N",slice(0,1)),("speed_rad_s",slice(1,7)),("torque_Nm",slice(7,13)),
       ("interval_N",slice(13,14)),("current_A",slice(14,20)),("mean_torque_Nm",slice(20,26)))
def rms(x):return np.sqrt((x*x).reshape(len(x),-1).mean(-1,dtype=float))
def score(y,x):
    e=y.astype(float)-x
    data={}
    for item,i in ITEMS:
        a=e[...,i];d=a[:,:,1:]-a[:,:,:1]
        data[item]=rms(a)
        data["slide_"+item]=rms(a[:,:,:,20:46])
        data["switch_"+item]=rms(a[:,:,:,20:25])
        data["action_"+item]=rms(d[:,:,:,25:])
        data["mechanism_"+item]=rms(a[:,1,:,20:]-a[:,0,:,20:])
        data["both_"+item]=rms(d[:,1,:,25:]-d[:,0,:,25:])
    return data
def run(out):
    x=labels("check");data={};seed=[];errors=[]
    for k in MODES:
        with np.load(verify(DIR/"woread"/k)/"predicted.npz")as a:y=a["y"].astype(float)
        data[k]=score(y.mean(0),x)
        for j,q in enumerate(y):
            seed.append(dict(method=k,slot=j,n=len(x),**{a:b.mean()for a,b in score(q,x).items()}))
        if k in KINDS:
            err=abs(y[:,:,:,:1,:25]-y[:,:,:,:,:25]).max()
            assert err<1.e-5;errors.append(err)
    t=np.arange(72);groups=dict(all=t,known=t[t%4<2],novel=t[t%4>=2],play=t[t%4==2],reversal=t[t%4==3])
    rows,pairs=comparison(data,groups,"joint",65011)
    for n,values in (("members",seed),("accuracy",rows),("contrast",pairs)):export(out/(n+".csv"),values)
    result(dict(n=72,paths=576,ticks=72*8*64,methods=len(MODES),shared=max(errors)))
def plan():return {"check":Task("mx_wograde.py",files=F)}
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
