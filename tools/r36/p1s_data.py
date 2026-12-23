"""P1S synthetic continuous pairs. Parameter switches never reach the estimator.
Same continuous motor state, different mechanism and prospective action interventions."""
import sys,os,time,hashlib,ctypes as ct,fcntl,subprocess as sp,json
from pathlib import Path
import numpy as np
import p1r_data as old
from p1r_data import co,m,p,SCALE,CUTS,START
from p1s_prior import D
TRAIN=tuple(f't{i:02}'for i in range(24))
TEST=('normal','heavy','far','up','down','friction','spring','joint','rest24','rest60','rest92','sticky','exact')
MIX=('normal','heavy','up','down','friction','spring','joint','rest24','sticky','exact')
TAGS={'pilot':(410000,512),'valid':(410001,4096),'cal':(410002,8192),'check':(410003,8192),
      **{k:(410010+i,4096)for i,k in enumerate(TRAIN)},**{k:(410100+i,2048)for i,k in enumerate(TEST)}}
ORDER=('pilot','valid',*TRAIN,'cal','check',*TEST)
K=8
SOURCES=m.CXX.split('extern "C" void run(')[0]+r"""
// Both real and counterfactual commands use the same RK4 kernel.
// Switch replacements from index 18 on change the constitutive laws only, with no impulse or reset.
static Model before(const double* p){
 return {p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],p[12],p[13],p[14],p[15],p[16],p[17]};
}
static Model after(Model a,const double* p){
 a.f=p[18];a.k=p[19];a.b=p[20];a.l=p[21];return a;
}
extern "C" void run(int n,int sub,int branches,const double* param,const double* cmds,
 const double* plans,double* tape,double* truth){
#pragma omp parallel for schedule(static)
 for(int row=0;row<n;row++){
    const double* p=param+row*22;
    Model m0=before(p),m1=after(m0,p);
    S state={}; double prev=0;
    for(int k=0;k<160;k++){
        double u=cmds[row*160+k];
        state=(k<p[16]?m0:m1).frame(state,prev,u,k,sub,tape+(row*160+k)*10);prev=u;
        if(k==79||k==111||k==159){
            int c=(k==79?0:(k==111?1:2));
            for(int b=0;b<branches;b++){
                S local=state;double cmd=u;
                for(int j=0;j<10;j++){
                    int at=(((row*3+c)*branches+b)*10+j);
                    local=(k+1+j<p[16]?m0:m1).frame(local,cmd,plans[at],k+1+j,sub,truth+at*10);cmd=plans[at];
                }
            }
        }
    }
 }
}
"""
def simulate(z,u,f,sub=4):
    name=hashlib.sha256(SOURCES.encode()).hexdigest()[:14]
    lib=D/'tmp'/('teacher_'+name+'.so')
    with (D/'state'/'compile.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not lib.exists():
            src=lib.with_suffix('.cpp');src.write_text(SOURCES)
            temp=lib.with_suffix('.part')
            sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fopenmp','-shared','-fPIC',str(src),'-o',str(temp)],check=True)
            temp.replace(lib)
    n,k=len(u),f.shape[2]
    assert z.shape==(n,22)and u.shape==(n,160)and f.shape==(n,3,k,10)and 1<=k<=128 and 1<=sub<=16
    assert (z[:,6:8]>=0).all()and(z[:,6]<=18).all()and(z[:,7]<=6).all()
    h=np.empty((n,160,10));y=np.empty((n,3,k,10,10))
    args=[np.ascontiguousarray(v,dtype=np.float64)for v in (z,u,f,h,y)]
    fn=ct.CDLL(str(lib)).run
    fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*5;fn.restype=None
    fn(n,sub,k,*[v.ctypes.data for v in args])
    assert np.isfinite(h).all()and np.isfinite(y).all() and max(abs(h).max(),abs(y).max())<200
    return h,y
def library(u,raw):
    # Keep the four original actions first. Add small, delayed pressure relief and a biphasic pulse.
    t=np.arange(10)
    last=u[:,np.asarray(CUTS)-1,None]
    shapes=[.38*np.exp(-np.maximum(0,t-i)/1.55)*(t>=i)for i in (1,2,3)]
    shapes.append(-.38*((t==0)-.7*(t==1)))
    return np.concatenate([raw,last[:,:,None,:]*np.array(shapes)],2)
def sample(tag,seed=None,n=None):
    if seed is None:seed,n=TAGS[tag]
    nc=n//2;assert n==2*nc
    rng=np.random.default_rng([seed,831])
    U=lambda a,b:rng.uniform(a,b,nc)
    duo=lambda x:np.repeat(x,2,0)
    groups=np.full(nc,tag,dtype='<U12')if tag in TEST else rng.choice(MIX,nc,p=[.26,.12,.09,.09,.075,.065,.055,.13,.045,.07])
    def source(name,offset):
        # R's historical motion, random streams are distinct from all P1R seeds.
        prev=old.TAGS[name];old.TAGS[name]=(seed+offset,n)
        try:return old.sample(name)
        finally:old.TAGS[name]=prev
    z0,u,v,noise,*_=source('normal',0)
    z=z0[::2].copy()
    b=source('heavy',20000)[0][::2]
    hard=(groups=='heavy')|((U(0,1)<.42)&~np.isin(groups,['normal','exact','sticky']))
    if tag=='far':z=source('far',30000)[0][::2].copy()
    else:z[hard]=b[hard]
    matched=groups=='exact';z[matched]=source('exact',40000)[0][::2][matched]
    up=groups=='up';down=groups=='down';both=groups=='joint'
    rising=up|(both&(U(0,1)<.5));falling=down|(both&~rising)
    z[rising,0]=U(.004,.009)[rising];z[falling,0]=U(.0145,.019)[falling]
    sticky=groups=='sticky'
    z[sticky,5]=U(.025,.18)[sticky];z[sticky,8]=U(.45,.85)[sticky]
    z[:,15]=z[:,0];z[:,16]=500
    z=np.column_stack([z,z[:,[4,1,2,5]]])
    z=duo(z)
    # Stationary twins keep the prior batch's amplitude contrast. Changed twins have a shared past.
    base=np.isin(groups,['normal','heavy','far'])
    z[1::2,4]=np.where(base,z[1::2,4]*.55,z[1::2,4]);z[1::2,18]=z[1::2,4]
    z[1::2,8]=np.where(matched,np.where(z[::2,8]>.39,.2,.6),z[1::2,8])
    change=np.isin(groups,['up','down','joint','friction','spring'])
    z[1::2,16]=np.where(change,rng.integers(92,112,nc),500)
    z[1::2,15]=np.where(rising,U(.015,.0195),np.where(falling,U(.0038,.0095),z[1::2,0]))
    factor=np.where(U(0,1)<.5,U(1.55,2.25),U(.3,.6))
    friction=(groups=='friction')|both
    elastic=(groups=='spring')|both
    z[1::2,18]=np.where(friction,np.clip(z[1::2,4]*factor,.012,.30),z[1::2,4])
    z[1::2,21]=np.where(friction,np.clip(z[1::2,5]/factor,.03,7.),z[1::2,5])
    ratio=np.where(U(0,1)<.5,U(.5,.76),U(1.3,1.7))
    z[1::2,19]=np.where(elastic,np.clip(z[1::2,1]*ratio,28,205),z[1::2,1])
    z[1::2,20]=np.where(elastic,np.clip(z[1::2,2]/ratio,.0003,.012),z[1::2,2])
    rest=np.isin(groups,['rest24','rest60','rest92','sticky'])
    durations=np.where(rest,rng.integers(4,69,nc),0)
    if tag in ('rest24','rest60','rest92'):durations[:]=int(tag[4:])
    if tag=='sticky':durations[:]=60
    if rest.any():
        # Both arms share the same device, noise and restart, but remember opposite preloads.
        j=np.flatnonzero(duo(rest));t=np.arange(160)[None]
        stop=155-duo(durations)[j,None];stamp=(t>=stop-7)&(t<155)
        side=np.sign(u[j,-1:]);u[j]=np.where(stamp,0.,u[j])
        u[j]+=((t>=stop-7)&(t<stop))*np.where(j[:,None]%2,1.,-1.)*side*duo(U(.052,.11))[j,None]
    # Other cuts may fall within the hold: prescribed proposals use the same frame command for both.
    menus=library(u,v)
    # Use the common preset reverse amplitude when a cut overlaps opposite preloads.
    for k in range(3):
        different=np.any(menus[::2,k]!=menus[1::2,k],axis=(1,2))
        if different.any():
            fallback=v[::2,k,1,0]
            shape=np.array([.38*np.exp(-np.maximum(0,np.arange(10)-i)/1.55)*(np.arange(10)>=i)for i in (1,2,3)]+[-.38*((np.arange(10)==0)-.7*(np.arange(10)==1))])
            menus[duo(different),k,4:]=duo(-fallback[different])[:,None,None]*shape
    np.testing.assert_array_equal(menus[::2],menus[1::2])
    return z,u,menus,noise,duo(np.array([TEST.index(k)for k in groups])),duo(durations)
def sign():return [co.sha(__file__),*old.sign()]
def path(tag):return D/'raw'/(tag+'.npz')
def read(tag,fields=None):
    f=path(tag)
    rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['source']==sign()and rec['sha']==co.sha(f)and rec['seed']==TAGS[tag][0]
    with np.load(f,allow_pickle=False)as box:return {k:box[k]for k in (fields or box.files)}
def generate(tag):
    f=path(tag)
    if f.with_suffix('.json').exists():read(tag,['commands']);return
    z,u,plans,eps,kind,gap=sample(tag)
    h,y=simulate(z,u,plans)
    np.testing.assert_array_equal(y[:,:,1,:2],y[:,:,3,:2])
    rx=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
    changed=(z[1::2,16]<160)
    np.testing.assert_array_equal(rx[::2,:92][changed],rx[1::2,:92][changed])
    np.testing.assert_array_equal(y[::2,0][changed],y[1::2,0][changed])
    if tag=='pilot':
        hv,yv=simulate(z,u,plans,8)
        rms=float(1000*np.mean((yv[...,3]-y[...,3])**2)**.5)
        assert rms<.03
        same=z[:,16]>160
        oldh,oldy=m.simulate(z[same,:18],u[same],plans[same,2,:4])
        np.testing.assert_array_equal(oldy,y[same,2,:4])
        np.testing.assert_array_equal(oldh,h[same])
        v=plans.copy();v[:,:,:,6:]*=-1.
        h2,y2=simulate(z,u,v)
        np.testing.assert_array_equal(h2,h);np.testing.assert_array_equal(y2[:,:,:,:6],y[:,:,:,:6])
        co.write(D/'reports'/'mesh.json',dict(n=len(z),unchanged=int(same.sum()),rms_mrad=rms,source=sign()))
    vals=dict(commands=u,rx=rx,plans=plans,history=h[:,:,:6],truth=y[...,:6],
              group=kind,rest=gap,params=z)
    co.save(f,**{k:v.astype('f')for k,v in vals.items()})
    co.write(f.with_suffix('.json'),dict(tag=tag,seed=TAGS[tag][0],n=len(u),parents=len(u)//2,source=sign(),sha=co.sha(f)))
    print('READY',tag,len(u)//2,flush=True)
def main():
    co.verify()
    with (D/'state'/'raw.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=set()
        for tag in ORDER:
            generate(tag)
            u=read(tag,['commands'])['commands'][::2]
            n=len(seen);seen.update(hashlib.sha256(v.tobytes()).digest()for v in u)
            assert len(seen)==n+len(u)
        co.write(D/'state'/'generated.json',dict(source=sign(),parents=len(seen),files={k:co.sha(path(k))for k in ORDER}))
if __name__=='__main__':main()
