"""Post-hoc support test. Run python pendulum_support.py /path/to/double_pendulum"""
import sys
from pathlib import Path
import numpy as np
import pendulum_check as pc
def main(path,third=False):
    a=pc.read(path,True)
    data={k:pc.features(z) for k,z in a.items()}
    for split in ['design_A.0','design_C.0']:
        tr={k:x for k,x in data.items() if k.startswith(split) and int(k[-6:-4])<=5}
        def history(x):
            # feature list is [dq,du] repeated 8 times, followed by current q and u
            z=x('diff_qu',0)
            u=z[:,None,-2:]
            du=z[:,:32].reshape(-1,8,4)[:,:,2:]
            return np.concatenate([u,u-np.cumsum(du[:,::-1],axis=1)],axis=1)
        def score_u(x):
            return np.max(abs(history(x)),axis=(1,2))
        bound=max(score_u(f).max() for _,_,f in tr.values())
        print('train',split,'history command max',bound)
        for extra in ([True] if third else [False,True]):
            if third:
                ts={k:x for k,x in data.items() if k.startswith('design_C.1')}
            else:
                ts={k:x for k,x in data.items() if not k.startswith(split) and (int(k[-6:-4])>5)==extra}
            print('key n reject current_max periodic_velocity gated_rmse')
            rows=[]
            for k,(y,v,f) in ts.items():
                xx=f('periodic_full',0)
                p=pc.ridge(np.vstack([g('periodic_full',0) for _,_,g in tr.values()]),
                       np.vstack([b.reshape(len(b),-1) for b,_,_ in tr.values()]),xx).reshape(y.shape)
                cv=v[:,None,:]*(np.arange(1,11)*.02)[None,:,None]
                reject=score_u(f)>bound+1.e-8
                gate=np.where(reject[:,None,None],cv,p)
                scores=[np.mean((y-z)**2)**.5*1000 for z in [p,cv,gate]]
                print(k,len(y),reject.sum(),np.max(abs(a[k][:,9:11])),*scores)
                rows.append([len(y),reject.sum()]+scores)
            rows=np.array(rows)
            print('extra',extra,'cuts, rejected',rows[:,:2].sum(axis=0),'file means',rows[:,2:].mean(axis=0))
if __name__=='__main__': main(Path(sys.argv[1]))
