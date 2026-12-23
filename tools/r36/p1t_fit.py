"""Reuse signed 48-frame fits where the exact same training parent is used, fit fresh histories once."""
import json,sys,fcntl,time,subprocess as sp
import numpy as np,torch as t
import p1s_acqworld as bank
from p1s_acqworld import fit,W,w,A
import p1t_data as d
from p1t_data import D,co,s,ORDER,TRAIN
def sign():return [co.sha(__file__),*d.sign(),co.sha(bank.__file__),*A.sign()]
def calibrated(k):
    if k in s.TRAIN:
        family,par,mass,c=fit.pick(k)
        j=np.column_stack([par[:,0,0],np.broadcast_to(w.INERTIA,(len(par),7))]).astype('f')
        return dict(family=family,par=par,mass=mass,context=c,j=j)
    return d.get('calibration',k,[d.rawsha(k),*sign()])
def stamp(k):
    if k in s.TRAIN:return [co.sha(fit.path(kind,k))for kind in ('base','bend')]
    return [d.digest('calibration',k)]
def one(k):
    if not d.file('calibration',k).with_suffix('.json').exists():
        obs=d.read(k,['commands','rx'])
        u=obs['commands'][:,:48];rx=obs['rx'][:,:48]
        cal=bank.calibrate(u,rx)
        d.save('calibration',k,[d.rawsha(k),*sign()],**cal)
    y=calibrated(k)
    np.testing.assert_allclose(y['mass'].sum(1),1.,atol=2e-6)
    if k in d.STRESS:
        for name,a in y.items():np.testing.assert_allclose(a[::2],a[1::2],rtol=2e-6,atol=3e-6)
    print('FIT',k,len(y['family']),int(y['family'].sum()),time.strftime('%T'),flush=True)
def previous(k):
    # Construct the previous method's frozen reference only on validation and test roots.
    n=d.TAGS[k][1]*2
    c=calibrated(k)
    obs=d.read(k,['commands','rx','plans'])
    u=obs['commands'];f=obs['plans']
    a=dict(initial=c['context'],prior=np.empty((n,112,21),'f'),event=np.empty((n,112,44),'f'),
        plan=np.empty((n,3,8,10,21),'f'),hard=np.empty((n,3,8,10,6),'f'))
    for ki,kind in enumerate(('base','bend')):
        ids=np.flatnonzero(c['family']==ki)
        for j in range(0,len(ids),384):
            r=ids[j:j+384];js=c['j'][r]
            h,g,sens=W.run(kind,c['par'][r],c['mass'][r],js,u[r],f[r])
            h=h[:,:,1:].transpose(0,2,1,3)
            x,o,m,_,_=A.assemble(u[r,48:],obs['rx'][r,48:],h,js,sens)
            mass=m[:,A.OFFSETS]
            a['prior'][r]=x;a['event'][r]=o
            a['plan'][r]=A.collapse(f[r],g.transpose(0,2,3,4,1,5),mass[:,:,None,None],js)
            index=mass.argmax(-1)
            a['hard'][r]=np.take_along_axis(g.transpose(0,2,1,3,4,5),index[:,:,None,None,None,None],axis=2)[:,:,0]
    if k=='unseen':
        for item in a.values():np.testing.assert_array_equal(item[::2],item[1::2])
    return a
def pref(k):return [*stamp(k),d.rawsha(k),*sign()]
def reference(k):return d.get('calibration',k+'_old',pref(k))
def main(mode):
    co.verify();t.set_num_threads(1)
    assert mode in ('calibrate','reference')
    with (D/'state'/(mode+'.lock')).open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes={}
        if mode=='calibrate':
            for k in ORDER:one(k)
            for k in (*s.TRAIN,*ORDER):hashes[k]=stamp(k)
        else:
            for k in ('pilot','valid','cal','check',*d.TEST):
                if not d.file('calibration',k+'_old').with_suffix('.json').exists():
                    d.save('calibration',k+'_old',pref(k),**previous(k))
                reference(k)
                hashes[k]=d.digest('calibration',k+'_old')
                print('PREVIOUS',k,flush=True)
        co.write(D/'state'/(mode+'.json'),dict(code=sign(),hashes=hashes))
if __name__=='__main__':main(sys.argv[1])
