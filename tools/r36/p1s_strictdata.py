"""Additional strictly independent development roots. Separate sealed synthetic label storage."""
import sys,os,fcntl,json
import numpy as np,torch as t
import p1s_data as d
from p1s_acqworld import W,A,calibrate
from p1s_data import co,D,p
R=D/'strict'
for name in ('observations','scoring','features','receipts','policies','results','predictions'):
    (R/name).mkdir(parents=True,exist_ok=True)
ROOTS={'fit':('fresh',410299,4096),'audit':('fresh',410300,4096),
       'far':('far',410301,2048),'joint':('joint',410302,2048),
       'rest92':('rest92',410303,2048),'sticky':('sticky',410304,2048)}
REG=co.TOP/'experiments/r36/p1s_strict.md'
def sign():return [co.sha(__file__),co.sha(sys.modules[calibrate.__module__].__file__),co.sha(REG),*A.sign()]
def file(where,k):return R/where/(k+'.npz')
def write(where,k,s,**values):
    f=file(where,k)
    assert all(np.isfinite(v).all()for v in values.values())
    assert not f.with_suffix('.json').exists()
    co.save(f,**values)
    co.write(f.with_suffix('.json'),dict(name=k,stage=where,sha=co.sha(f),source=s))
def read(where,k,s):
    f=file(where,k);a=json.loads(f.with_suffix('.json').read_text())
    assert a['sha']==co.sha(f)and a['stage']==where and a['name']==k and a['source']==s
    with np.load(f,allow_pickle=False)as z:return {key:z[key]for key in z.files}
def generate(k):
    name,seed,n=ROOTS[k]
    z,u,f,e,*_=d.sample(name,seed,2*n)
    h,y=d.simulate(z,u,f)
    rx=np.rint((h[:,:,:3]+e)/p.UNIT)*p.UNIT
    assert np.array_equal(f[::2],f[1::2])
    labels=y[:,2,:,:,:6].astype('f')
    # Confirm exact common prefix for all six output channels, for each action and history.
    diff=(f[:,2]!=f[:,2,:1])
    for j in range(1,8):
        common=~np.maximum.accumulate(diff[:,j],axis=1)
        np.testing.assert_array_equal(labels[:,j][common],labels[:,0][common])
    for where,val in [('scoring',dict(y=labels)),('observations',dict(u=u,rx=rx,f=f))]:
        rec={a:v.astype('f')for a,v in val.items()}
        if file(where,k).with_suffix('.json').exists():
            old=read(where,k,sign())
            for a in old:np.testing.assert_array_equal(old[a],rec[a])
        else:write(where,k,sign(),**rec)
    print('NEW ROOT',k,n,flush=True)
def pack(x):
    assert set(x)=={'u','f','rx'}
    u=x['u'];f=x['f'];n=len(u)
    cal=calibrate(u[:,:48],x['rx'][:,:48])
    out=dict(initial=cal['context'],prior=np.empty((n,112,21),'f'),event=np.empty((n,112,44),'f'),
         plan=np.empty((n,8,10,21),'f'),commands=f[:,2])
    for j,kind in enumerate(('base','bend')):
        ids=np.flatnonzero(cal['family']==j)
        for i in range(0,len(ids),384):
            rows=ids[i:i+384]
            js=cal['j'][rows]
            a,g,s=W.run(kind,cal['par'][rows],cal['mass'][rows],js,u[rows],f[rows])
            h=a[:,:,1:].transpose(0,2,1,3)
            p,o,m,_,_=A.assemble(u[rows,48:],x['rx'][rows,48:],h,js,s)
            out['prior'][rows]=p;out['event'][rows]=o
            out['plan'][rows]=A.collapse(f[rows,2],g[:,:,2].transpose(0,2,3,1,4),m[:,-1,None,None],js)
    return out
def main(mode):
    co.verify();t.set_num_threads(1)
    assert mode in ('raw','pack')
    with (R/'receipts'/(mode+'.lock')).open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=set();keys=('observations','scoring')if mode=='raw'else('features',)
        for k in ROOTS:
            if mode=='raw':
                generate(k)
                x=read('observations',k,sign())
                initial=len(seen);seen.update(a.tobytes()for a in x['u'][::2])
                assert len(seen)==initial+len(x['u'])//2
            else:
                if not file('features',k).with_suffix('.json').exists():
                    inputs=read('observations',k,sign())
                    write('features',k,sign(),**pack(inputs))
                n=len(read('features',k,sign())['initial'])//2
                assert n==ROOTS[k][2]
                print('FEATURES',k,n,flush=True)
        co.write(R/'receipts'/(mode+'.json'),dict(code=sign(),hashes={k:{r:co.sha(file(r,k))for r in keys}for k in ROOTS}))
if __name__=='__main__':main(sys.argv[1])
