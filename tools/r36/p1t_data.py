"""Fresh P1T parents, joint latent mechanisms and tests where new information is unavailable."""
from pathlib import Path
import ctypes as ct,os,sys,hashlib,json,fcntl,subprocess as sp
import numpy as np
import p1s_data as s
from p1s_data import co,SCALE,p,CUTS
D=co.RUN/'p1t'
for name in ('raw','calibration','refine','physical','features','scratch','state','models','resume','logs','reports','forecasts','scores'):
    (D/name).mkdir(parents=True,exist_ok=True)
REG=co.TOP/'experiments/r36/p1t_plan.md'
ADD=tuple(f'a{i:02}'for i in range(8))
TRAIN=(*s.TRAIN,*ADD)
STRESS=('clock','combined','idle_j','idle_f','idle_k','idle_all','rest99','unseen')
KINDS=('preload',*STRESS[:6],'moving_j')
TEST=(*s.TEST,*STRESS)
TAGS={'pilot':(510000,256),'valid':(510001,2048),'cal':(510002,4096),'check':(510003,4096),
    **{k:(510010+i,2048)for i,k in enumerate(ADD)},**{k:(510100+i,1024)for i,k in enumerate(TEST)}}
ORDER=('pilot','valid',*ADD,'cal','check',*TEST)
CXX=s.SOURCES.replace('a.l=p[21];','a.l=p[21];a.tx=p[22];').replace('param+row*22','param+row*23')
assert 'a.tx=p[22]'in CXX and 'param+row*23'in CXX
def sign():return [co.sha(__file__),co.sha(REG),*s.sign()]
def file(stage,k):return D/stage/(k+'.npz')
def digest(stage,k):return co.sha(file(stage,k))
def save(stage,k,source,**values):
    f=file(stage,k)
    assert not f.with_suffix('.json').exists(),f
    assert all(v.dtype.kind in 'iufb'and np.isfinite(v).all()for v in values.values()),k
    co.save(f,**values)
    co.write(f.with_suffix('.json'),dict(tag=k,source=source,sha=co.sha(f),stage=stage))
def get(stage,k,source,fields=None):
    f=file(stage,k)
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['source']==source and meta['stage']==stage and meta['tag']==k and meta['sha']==co.sha(f),f
    with np.load(f,allow_pickle=False)as a:return {key:a[key]for key in (fields or a.files)}
def read(k,fields=None):
    if k in s.TRAIN:
        want=['commands','rx','plans','history','truth','group','rest','params']if fields is None else fields
        vals=s.read(k,want)
        if 'params'in vals:vals['params']=extend(vals['params'])
        return vals
    return get('raw',k,sign(),fields)
def rawsha(k):return co.sha(s.path(k))if k in s.TRAIN else digest('raw',k)
def simulate(z,u,plans,sub=4):
    assert z.shape==(len(u),23) and u.shape==(len(z),160)and plans.shape==(len(z),3,8,10)
    assert np.all(z[:,[6,22]]>=1)and z[:,[6,22]].max()<=18 and z[:,7].max()<=6
    path=D/'scratch'/('intervene_'+hashlib.sha256(CXX.encode()).hexdigest()[:16]+'.so')
    if not path.exists():
        src=path.with_suffix('.cpp');src.write_text(CXX)
        dest=path.with_suffix('.part')
        sp.run(['g++','-O3','-ffp-contract=off','-fPIC','-fopenmp','-std=c++17','-shared',str(src),'-o',str(dest)],check=True)
        dest.replace(path)
    fn=ct.CDLL(str(path)).run
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
    h=np.empty((len(u),160,10));y=np.empty((len(u),3,8,10,10))
    args=[np.ascontiguousarray(v,dtype='d')for v in (z,u,plans,h,y)]
    fn(len(u),sub,8,*[v.ctypes.data for v in args])
    assert all(np.isfinite(v).all()and abs(v).max()<200 for v in (h,y))
    return h,y
def extend(z):return np.column_stack([z,z[:,6]])
def draw(tag):
    seed,n=TAGS[tag]
    if tag in s.TEST:
        z,u,v,e,g,r=s.sample(tag,seed,2*n)
        return extend(z),u,v,e,g,r
    combo=tag not in STRESS and tag not in ADD
    rng=np.random.default_rng([seed,3595])
    count=n//2 if combo else n
    # A separate seed stream for the original-distribution half of mixed roots.
    normal=s.sample('normal',seed,2*count)
    heavy=s.sample('heavy',seed+70000,2*count)[0]
    z,u,plan,e,g,r=normal
    z=z[::2].copy()
    U=lambda a,b:rng.uniform(a,b,count)
    coin=lambda:U(0.,1.)<.5
    pair=lambda x:np.repeat(x,2,axis=0)
    extreme=coin()
    z[extreme]=heavy[::2][extreme]
    up=coin()
    z[:,0]=np.where(up,U(.004,.009),U(.0145,.019))
    z[:,15]=z[:,0];z[:,16]=500
    z=pair(extend(z))
    if tag in STRESS:group=np.full(count,tag,dtype='<U12')
    else:group=np.array(KINDS)[rng.permutation(count)%len(KINDS)]
    flag=lambda *names:np.isin(group,names)
    isload=flag('combined','moving_j','idle_j','idle_all','unseen')
    isdry=flag('combined','idle_f','idle_all','unseen')
    isgear=flag('combined','idle_k','idle_all','unseen')
    isclock=flag('clock','combined','idle_all','unseen')
    opposite=flag('preload','rest99')
    idle=np.char.startswith(group,'idle_')|opposite
    gap=np.where(idle,rng.integers(5,95,count),0)
    if tag in STRESS and idle.any():gap[:]=99 if tag=='rest99'else 60
    boundary=155-gap
    at=np.where(idle,boundary+np.floor(U(0,1)*gap),rng.integers(92,112,count))
    a=z[1::2]
    a[:,16]=np.where(opposite,500,np.where(group=='unseen',160,at))
    a[:,15]=np.where(isload,np.where(up,U(.015,.0195),U(.0038,.0095)),a[:,0])
    factor=np.where(coin(),U(.3,.6),U(1.55,2.25))
    ratio=np.where(coin(),U(.50,.76),U(1.3,1.7))
    a[:,18]=np.where(isdry,np.clip(a[:,4]*factor,.012,.30),a[:,4])
    a[:,21]=np.where(isdry,np.clip(a[:,5]/factor,.03,7.),a[:,5])
    a[:,19]=np.where(isgear,np.clip(a[:,1]*ratio,28.,205.),a[:,1])
    a[:,20]=np.where(isgear,np.clip(a[:,2]/ratio,.0003,.012),a[:,2])
    a[:,22]=np.where(isclock,a[:,6]+np.where(a[:,6]<=9,1.,-1.)*rng.integers(2,7,count),a[:,6])
    if idle.any():
        side=np.sign(u[::2,-1])*np.where(coin(),1.,-1.)
        pulse=pair(U(.052,.11)*side)
        pulse[1::2]*=np.where(opposite,-1.,1.)
        start=pair(boundary)[:,None];ticks=np.arange(160)
        rewrite=pair(idle)[:,None]&(ticks>=start-7)&(ticks<155)
        u=np.where(rewrite,(ticks<start)*pulse[:,None],u)
        v=s.library(u,plan[:,:,:4])
        for k in range(3):
            mask=pair((v[::2,k]!=v[1::2,k]).any((1,2)))
            v[mask,k]=plan[mask,k]
        plan=v
    code=pair(np.asarray([100+(*KINDS,'rest99','unseen').index(k)for k in group]))
    result=(z,u,plan,e,code,pair(gap))
    if combo:
        b,cmd,f,noise,g,r=s.sample('extra',seed+100000,n)
        result=tuple(np.concatenate([x,y])for x,y in zip(result,(extend(b),cmd,f,noise,g,r)))
        # Shuffle parent pairs, not individual histories.
        ids=(2*rng.permutation(n)[:,None]+[0,1]).reshape(-1)
        result=tuple(x[ids]for x in result)
    return result
def labels(z):
    ticks=np.arange(48,160)
    changed=np.stack([z[:,0]!=z[:,15],z[:,4]!=z[:,18],z[:,1]!=z[:,19],z[:,6]!=z[:,22]],1)
    return ((ticks[None,:,None]>=z[:,16,None,None])&changed[:,None]).astype('f')
def one(tag):
    if file('raw',tag).with_suffix('.json').exists():read(tag,['commands']);return
    z,u,v,eps,g,r=draw(tag)
    h,y=simulate(z,u,v)
    np.testing.assert_array_equal(v[::2],v[1::2])
    np.testing.assert_array_equal(y[:,:,1,:2],y[:,:,3,:2])
    rx=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
    changing=z[1::2,16]<500
    shared=(np.arange(160)[None]<z[1::2,16:17])&changing[:,None]
    np.testing.assert_array_equal(rx[::2][shared],rx[1::2][shared])
    if tag in ('unseen','clock','combined'):
        np.testing.assert_array_equal(y[::2,0],y[1::2,0])
    if tag=='unseen':
        np.testing.assert_array_equal(rx[::2],rx[1::2])
        assert not labels(z).any()and not np.array_equal(y[::2,2],y[1::2,2])
    if tag=='pilot':
        old=z[:,22]==z[:,6]
        ha,ya=s.simulate(z[old,:22],u[old],v[old])
        np.testing.assert_array_equal(h[old],ha);np.testing.assert_array_equal(y[old],ya)
        finer=simulate(z,u,v,8)[1]
        diff=float(1000*np.sqrt(np.mean((y[...,3]-finer[...,3])**2)))
        assert diff<.035
        co.write(D/'reports'/'numerics.json',dict(code=sign(),rms_mrad=diff,unchanged_tx=int(old.sum()),histories=len(u)))
    a=dict(commands=u,rx=rx,plans=v,history=h[:,:,:6],truth=y[...,:6],params=z,group=g,rest=r)
    save('raw',tag,sign(),**{k:item.astype('f')for k,item in a.items()})
    print('GENERATED',tag,len(z)//2,'events',changing.sum(),flush=True)
def main():
    co.verify()
    with (D/'state'/'raw.lock').open('a')as g:
        fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=set();hashes={}
        for k in (*s.TRAIN,*ORDER):
            if k not in s.TRAIN:one(k)
            u=read(k,['commands'])['commands'][::2]
            before=len(seen);seen.update(hashlib.sha256(x.tobytes()).digest()for x in u)
            assert len(seen)==before+len(u)
            hashes[k]=rawsha(k)
        assert len(seen)==65536+256+2048+8192+21*1024
        co.write(D/'state'/'raw.json',dict(code=sign(),files=hashes,parents=len(seen)))
        print('TOTAL',len(seen),flush=True)
if __name__=='__main__':main()
