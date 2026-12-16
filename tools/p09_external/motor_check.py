"""Offline exploratory benchmark for TMotorCANControl CSV. No hardware dependencies.
Use python motor_check.py /path/to/sys_ID_final
Source https://github.com/neurobionics/TMotorCANControl/tree/bb8d07102dc43fb39ea77d04020415dbfbc72de6/src/TMotorCANControl/test/saved_logs/sys_ID_final
Requires Python 3.9+ and NumPy. This script neither downloads nor redistributes the raw CSV.
"""
from pathlib import Path
import sys, hashlib, numpy as np
ref = {
  'trial1.csv':'951c4b7b1aa189f27bbeadeab02ededbdfcf99b2',
  'trial2.csv':'3541b492b119a6247110a894cad9b1bb513c2548',
  'trial3.csv':'264498201b5f25249b38751404e1a8b433eb6c3d',
  'trial5.csv':'94e7e228c32aa361e318473fd1ed9d62d03376b5',
  'trial6.csv':'5bf4e77fc2907a46fce3f890bb2ecf82965d80bf',
  'trial8.csv':'13328abf7d1ea8364beece1ec9aa5426f30e4637',
  'trial9-compensation.csv':'6badaeaf3ff2dae5e44e5b0f64f40331b42b581b'
}
def read(root):
    trajectories = {}
    for name, digest in ref.items():
        b=(root / name).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==digest,name
        a=np.loadtxt(b.splitlines()[1:], delimiter=',')
        assert np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
        print(name, len(b), a.shape, 'median dt (ms)', np.median(np.diff(a[:,0]))*1e3)
        if a.shape[1]==7: assert (a[:,6]==0).all()
        trajectories[name]=a
    return trajectories
def switches(x):
    # At the row with a new command, use only current and previous commands.
    # All future command values stay constant over this scoring interval.
    t, u, y=x[:,0], x[:,1], -x[:,2]   # same sign as upstream torque fit
    i=np.flatnonzero(np.diff(u)!=0)+1
    j=i[:,None]+np.arange(1,21)
    assert np.allclose(t[j]-t[i,None],np.arange(1,21)*.01,atol=1e-6)
    assert (u[j]==u[i,None]).all()
    return u[i-1,None],u[i,None],y[j]
def lag(s,d):
    prev,now,_=s
    return np.where(np.arange(1,21)<d,prev,now)
def rmse(s,p):
    return np.mean((s[-1]-p)**2)**.5
def fit(s):
    # choose pure delay d from trial5 only; estimate FIR step shape after d
    d=min(range(0,9),key=lambda i:rmse(s,lag(s,i)))
    up,u,y=s
    delta=u-up
    a=(delta*(y-up)).sum(axis=0)/(delta**2).sum()
    a[np.arange(1,21)<d]=0.
    return d,a
def main(root):
    data=read(root)
    d,a=fit(switches(data['trial5.csv']))
    print('selected delay in nominal rows',d, 'step shape',a)
    print('file / events / RMSE instant, lag, fitted step shape, old, lag-minus-one, lag-plus-one / Nm')
    for name in list(ref)[3:]:
        s=switches(data[name])
        up,u,y=s
        pred=[lag(s,0),lag(s,d),up+(u-up)*a,lag(s,99),lag(s,d-1),lag(s,d+1)]
        print(name,len(u),*[round(rmse(s,p),6) for p in pred])
if __name__=='__main__': main(Path(sys.argv[1]))
