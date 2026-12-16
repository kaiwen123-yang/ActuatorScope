"""Exploratory two-axis replay on DFKI's real experiment_records.
Run python pendulum_check.py /path/to/double_pendulum [--extra]
Ref https://github.com/dfki-ric-underactuated-lab/double_pendulum/tree/1e8544e67f3da72a51ee52fbbb278e131ce2a43f/data/experiment_records
Offline CPU only. Python 3.9+, NumPy. Inputs are never downloaded by this script.
"""
import sys,hashlib
import numpy as np
from pathlib import Path
files={
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_00.csv": "7553373284bb29189badb679bc0b220c242fc5fd",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_01.csv": "3af67084cc711d472541cf4a430d6d3dd5c8a60f",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_02.csv": "c2e735221841fc6141c280ac8aaa18d42e5c035c",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_03.csv": "81b5e02dff94351bf97410a68b388d6ae406ecf4",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_04.csv": "47347aca69dfbd1b2c0ee428dc9faff98f74841c",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_05.csv": "b002932838e911b74ac8f6842692d94c98e89678",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_00.csv": "88df44fc99d1f7b830e7534dede2673a7ffd5ac6",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_01.csv": "9bb2738ecf8b9d17ffbf84f38a921d51d20e9fd2",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_02.csv": "670ef0b25b47a81d5c2a97132d7c851b10f8d72a",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_03.csv": "4ce8b2408f5af34575b7a2f1becdb2c477f732a6",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_04.csv": "993e72a6800450a4d6fb0d384c4540e891b8daa7",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_05.csv": "f1107103e8c162639683a379968de5d1b1c77fb1"
}
models=['hold','constant_velocity','diff','diff_qu','full','full_logged_u','periodic_qu','periodic_full','periodic_full_logged_u']
additional={
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_06.csv": "202720b9f3b9e00f6e7dcb6a9aecc1a6702e8965",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_07.csv": "b86d595153e70c83fa66f1cc3b1466b9f7d0e6df",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_08.csv": "b6c4681682ddb6ec1a6c91d49caf6dfbccef9421",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_09.csv": "4cbb3a8ff24399bc1b827108b267d9f5177c6da3",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_10.csv": "5454380a17a05a7ac356ee1c9e1a88362ef97c9e",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_11.csv": "cd1ee1234a135aa03db613dc3974f84a72596adb",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_12.csv": "1a4c2eb70bdfa3469b8ed9929709d84b3821cc82",
  "data/experiment_records/design_A.0/20220815/sys_id/trajectory_13.csv": "e083634b5cd9b9718db3a03dd66072c22b70c997",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_06.csv": "e4d93c821e22e3188e22456e48156c3512d8a22d",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_07.csv": "18f427392c040fce2958b363261232512da553fe",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_08.csv": "91cf4a3dd49a9e2c17e969c35235f2a4b50f94bb",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_09.csv": "a4b11762b81737543113455874dfae041131ce6c",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_10.csv": "d4cdc340a20049222b8de2640dd1cc727b2c71e7",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_11.csv": "10c878973a92d1b6283c3a104fe9715135f3e162",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_12.csv": "cf0051acc0bafc735bf2ee2c36a460d79cd8e544",
  "data/experiment_records/design_C.0/20220914/sys_id/trajectory_13.csv": "0838e87d17883d3aee4fc6f96a7d98f7c518748a"
}
def read(root,extra):
    result={}
    for name,digest in (files|additional if extra else files).items():
        path=root/name
        key=name.split('/')[2]+'_'+path.name
        if key.startswith('design_C.1'): key='design_C.1_'+name.split('/')[-2]+'_trajectory.csv'
        if not path.is_file(): path=root/key
        raw=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==digest,key
        header=raw.splitlines()[0].decode().strip().split(',')
        keep=['time']+[stem+str(i) for stem in ['pos_meas','vel_meas','pos_filt','vel_filt','tau_con','tau_fric','tau_meas'] for i in [1,2]]
        a=np.loadtxt(raw.splitlines()[1:],delimiter=',',usecols=[header.index(f) for f in keep])
        assert a.shape[1]==15 and np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
        print(key,"max friction term",np.abs(a[:,11:13]).max())
        result[key]=a
    return result
def features(a):
    t=a[:,0]
    i=np.searchsorted(t,0.16)
    ids=[]
    while i<len(t) and t[i]+0.2<=t[-1]:
        ids.append(i)
        i=np.searchsorted(t,t[i]+.2)
    tc=t[ids,None]
    ix=np.searchsorted(t, tc-.02*np.arange(8,-1,-1), side='right')-1
    assert (ix>=0).all() and (t[ix]<=tc).all()
    q=a[ix,1:3]
    v=a[ix,3:5]
    u=a[ix,9:11]
    torque=a[ix,13:15]
    # 10 outputs: relative to the last observed joint positions
    ts=tc+.02*np.arange(1,11)
    target=np.stack([np.interp(ts,t,a[:,j]) for j in (1,2)],axis=-1)-q[:,[-1]]
    future_i=np.searchsorted(t,tc+.02*np.arange(1,10),side='right')-1
    future_u=a[future_i,9:11]-u[:,[-1]]
    inc=np.concatenate([np.diff(q,axis=1),np.diff(u,axis=1)],axis=-1).reshape(len(ix),-1)
    qu=np.column_stack([inc,q[:,-1],u[:,-1]])
    full=np.column_stack([qu,v.reshape(len(ix),-1),torque.reshape(len(ix),-1)])
    periodic=np.column_stack([inc,np.sin(q[:,-1]),np.cos(q[:,-1]),u[:,-1]])
    periodic_full=np.column_stack([periodic,v.reshape(len(ix),-1),torque.reshape(len(ix),-1)])
    def x(model,h): # h=0 is t+20 ms, no future logged control at this point
        if model=='diff': return inc
        if model=='diff_qu': return qu
        if model=='periodic_qu': return periodic
        if model=='periodic_full': return periodic_full
        if model=='periodic_full_logged_u': return np.column_stack([periodic_full,future_u[:,:h].reshape(len(ix),-1)])
        if model=='full': return full
        if model=='full_logged_u': return np.column_stack([full,future_u[:,:h].reshape(len(ix),-1)])
    return target,v[:,-1],x
def ridge(train_x,train_y,x):
    mu=train_x.mean(axis=0)
    std=train_x.std(axis=0)
    std[std<1e-10]=1.
    z=(train_x-mu)/std
    y0=train_y.mean(axis=0)
    coef=np.linalg.solve(z.T@z+len(z)*.001*np.eye(z.shape[1]),z.T@(train_y-y0))
    return (x-mu)/std@coef+y0
def score(training,testing):
    out=[]
    for name,(y,v,x) in testing.items():
        row=[]
        for model in models:
            if model=='hold': pred=np.zeros_like(y)
            elif model=='constant_velocity': pred=v[:,None,:]*(np.arange(1,11)*.02)[None,:,None]
            else:
                pred=np.stack([ridge(np.vstack([f(model,h) for _,_,f in training.values()]),
                                     np.vstack([z[:,h] for z,_,_ in training.values()]),x(model,h))
                                   for h in range(10)],axis=1)
            row.append(round(float(np.mean((y-pred)**2)**.5*1000),6))
        out.append(row)
        print(name,len(y),*row)
    print('unweighted file means',np.mean(out,axis=0).round(6))
def main(root):
    records=read(root,'--extra' in sys.argv)
    print(len(records),'files',sum(map(len,records.values())),'rows')
    fs={k:features(a) for k,a in records.items()}
    for k,a in records.items():
        print(k,'axis 2 max abs',np.max(abs(a[:,2])),'max dt ms',np.max(np.diff(a[:,0]))*1000)
    print(models)
    for split in ['design_A.0','design_C.0']:
        print('train',split)
        score({k:v for k,v in fs.items() if k.startswith(split) and int(k[-6:-4])<=5},
              {k:v for k,v in fs.items() if not k.startswith(split) and int(k[-6:-4])<=5})
        if '--extra' in sys.argv:
            print('additional files (06 to 13)')
            score({k:v for k,v in fs.items() if k.startswith(split) and int(k[-6:-4])<=5},
                  {k:v for k,v in fs.items() if not k.startswith(split) and int(k[-6:-4])>5})
if __name__=='__main__': main(Path(sys.argv[1]))
