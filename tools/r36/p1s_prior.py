"""P1S prior-task feasibility and action library pilot. Uses teacher data only for bounds."""
import numpy as np,json,time
from pathlib import Path
import p1r_data as r
from p1r_data import co,m
import p1r_actions as c
D=co.RUN/'p1s'
for k in ('state','logs','reports','tmp','raw','base','bend','world','pack','models','resume','pred'):
    (D/k).mkdir(exist_ok=True,parents=True)
def audit(y):
    g=c.load_cost(y);b=c.burden(y)
    feasible=(b<=b[:,:1]+1.e-7).all(-1)
    improve=g<g[:,:1]-.01
    better=(feasible&improve)
    advantage=g[:,0]-np.where(feasible,g,np.inf).min(1)
    return dict(n=len(g),improves=int(improve.any(1).sum()),admissible=int(feasible[:,1:].any(1).sum()),
         both=int(better.any(1).sum()),oracle=float(advantage.mean()),at_five_pct_floor=max(0.,1-feasible[:,1:].any(1).sum()/int(np.ceil(.05*len(g)))))
def designs(u):
    # All proposals are precommitted functions of the issued reference. No latent data.
    n=len(u)
    last=u[:,-1:]
    t=np.arange(10)
    rows=[last*0*t];labels=['zero']
    for offset in (0,1,2,3,4,5,6):
        for kind,shape in (('exp',np.exp(-np.maximum(0,t-offset)/1.55)*(t>=offset)),
                           ('pair',(t==offset)*1.-.7*(t==offset+1))):
            for amplitude in (-.38,-.16,-.07,-.03,.03,.08,.18,.38):
                rows.append(amplitude*last*shape)
                labels.append(str((offset,kind,amplitude)))
    return labels,np.stack(rows,1)
def pilot(tag):
    z,commands,v,eps,kind,rest,_=r.sample(tag)
    names,options=designs(commands)
    all_y=[];table=[]
    for i in range(1,options.shape[1],3):
        idx=[0,*range(i,min(i+3,len(names)))]
        inp=options[:,idx]
        if len(idx)<4:inp=np.concatenate([inp,np.zeros((len(z),4-len(idx),10))],1)
        y=m.simulate(z,commands,inp)[1]
        all_y.extend([y[:,j]for j in range(1,len(idx))])
    y=np.stack([y[:,0],*all_y],1)
    g=c.load_cost(y);b=c.burden(y);good=(b<=b[:,:1]+1.e-7).all(-1)
    gain=(g[:,:1]-g)*good
    for i,label in enumerate(names):table.append([label,int((gain[:,i]>.01).sum()),float(gain[:,i].clip(min=0).mean())])
    valid=np.zeros(len(g))
    for i in range(10):
        j=np.argmax((np.maximum(gain,valid[:,None])-valid[:,None]).mean(0))
        valid=np.maximum(valid,gain[:,j])
        print(tag,i,names[j],float(valid.mean()),int((valid>.01).sum()),flush=True)
    return dict(whole=audit(y),per_proposal=table)
if __name__=='__main__':
    co.verify()
    old={k:audit(r.load(k,['truth'])['truth'][:,2])for k in ('valid',*r.TEST)}
    v={k:pilot(k)for k in ('pilot','valid')}
    co.write(D/'reports'/'prior.json',dict(old=old,pilot=v,scope='retrospective prior simulation, validation for new menu design only',code=co.sha(__file__)))
