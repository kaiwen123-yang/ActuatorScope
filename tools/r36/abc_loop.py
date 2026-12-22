"""ABC1L. Causal receding horizon execution, shared-prefix cache, no controller access to truth."""
from common import *
import abc_plant as p,abc_info as inf,abc_net as net,abc_probe as probe
import ctypes as ct,subprocess,sys
from concurrent.futures import ProcessPoolExecutor
import torch as t
from scipy.special import softmax

ROOT=p.BASE/'loop'
ROOT.mkdir(exist_ok=True)
TAGS={"check":(370130,16),"match":(370131,1024),"offset":(370132,1024)}
POLICIES=['hold','lock','robust','map','mean','known','joint1','joint2','joint3']
SRC=p.SRC.split('extern "C"')[0]+r"""
#include <map>
#include <array>
struct State{
 double x[7]={},ee=0,ip=0,tp=0,sat=0;
 void tick(const Plant &a,const double* c,const int* path,int time,int sign,int sub){
   int d=time-a.lag;
   double u=c[(240+d)/10]+(d>=0?path[d/20]*c[44]:0.);
   a.ms(x,u,(time>=65&&time<129)?sign*c[45]:0.,sub);
   double e=x[2]-c[24+time/10];
   ee+=e*e;ip=max(ip,abs(x[4]));tp=max(tp,abs(a.shaft(x)));
   sat+=abs(a.kp*(x[5]-x[0])-a.kd*x[1])>=a.kt*a.imax;
 }
 double cost()const{return 1000*sqrt(ee/200)+2*(ip+tp);}
};
Plant plant(const double* r){
 return Plant{r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7],r[8],r[9],r[10],r[11],int(nearbyint(r[12]))};
}
State init(const double* r,const double* c,int sub){
 Plant a=plant(r);State s;s.x[1]=r[15];s.x[2]=-r[13];s.x[6]=r[14];
 for(int i=0;i<240;i++)a.ms(s.x,i<a.lag?0:c[(i-a.lag)/10],0,sub);
 return s;
}
struct Node {State s[64];double cost[64][3];};
using Cache=map<int,Node>;
void plan(double* costs,const State &state,const Plant &a,const double* c,int* path,int k,int sign){
 for(int b=-1;b<=1;b++){
  path[k]=b;State f=state;
  for(int j=20*k;j<200;j++)f.tick(a,c,path,j,sign,2);
  costs[b+1]=f.cost();
 }
 path[k]=0;
}
double logmeasure(const double *x,const double *obs,const double *std){
 double v=0;
 for(int i=0;i<2;i++){
  double delta=i?.02:.001;
  double z=(x[i?4:0]-obs[i])/std[i];
  v-=2*log1p(z*z/(3*(1+pow(delta/std[i],2)/12)));
 }
 return v;
}
extern "C" void trial(const double* par,const double* c,const double* actual,
 const double* start,const double* std,const double* noise,double* result){
 Plant teacher=plant(actual);
 State init_true=init(actual,c,4);
 Cache cache;
 for(int m=0;m<9;m++)for(int sg=-1;sg<=1;sg+=2){
  double* r=result+(m*2+(sg+1)/2)*28;
  double logw[64],w[64];int path[10]={};
  for(int j=0;j<64;j++)logw[j]=start[m*32+j/2]-log(2.);
  State real=init_true;
  State known[2]={init(actual,c,2),init(actual,c,2)};
  int key=1;
  for(int k=0;k<10;k++){
   double sum=0,mx=*max_element(logw,logw+64);
   for(int j=0;j<64;j++){w[j]=exp(logw[j]-mx);sum+=w[j];}
   double ess=0;
   for(double &a:w){a/=sum;ess+=a*a;}
   r[8+k]=1/ess;
   double cost[3]={};
   Node* node=nullptr;
   if(m!=0 && m!=5){
     auto it=cache.try_emplace(key);
     node=&it.first->second;
     if(it.second){
       for(int j=0;j<64;j++){
         Plant a=plant(par+16*(j/2));
         State &z=node->s[j];
         if(k==0)z=init(par+16*(j/2),c,2);
         else{
           z=cache.at(key/3).s[j];
           for(int i=k*20-20;i<k*20;i++)z.tick(a,c,path,i,2*(j%2)-1,2);
         }
         plan(node->cost[j],z,a,c,path,k,2*(j%2)-1);
       }
     }
   }
   if(m==4||m==5){
     double point[16]={},pr[2]={};
     for(int j=0;j<64;j++){
       pr[j%2]+=w[j];
       for(int a=0;a<16;a++)point[a]+=w[j]*par[(j/2)*16+a];
     }
     if(m==5)copy(actual,actual+16,point);
     Plant a=plant(point);
     for(int z=0;z<2;z++){
       State x=init(point,c,2);
       for(int i=0;i<k*20;i++)x.tick(a,c,path,i,2*z-1,2);
       double pred[3];plan(pred,x,a,c,path,k,2*z-1);
       for(int i=0;i<3;i++)cost[i]+=pr[z]*pred[i];
     }
   }else if(m==3){
     int best=0;
     for(int j=2;j<64;j+=2)if(w[j]+w[j+1]>w[best]+w[best+1])best=j;
     for(int j=best;j<best+2;j++)for(int i=0;i<3;i++)cost[i]+=w[j]*node->cost[j][i];
   }else if(m!=0){
     for(int j=0;j<64;j++)for(int i=0;i<3;i++)cost[i]+=w[j]*node->cost[j][i];
   }
   // The first observation from a fork occurs after committing its actual movement.
   int pick=m==0?1:int(min_element(cost,cost+3)-cost);
   path[k]=pick-1;r[18+k]=path[k];
   key=key*3+pick;
   double y[2][2];
   for(int i=20*k;i<20*(k+1);i++){
     real.tick(teacher,c,path,i,sg,4);
     if(i%10==9){
       for(int l=0;l<2;l++){
         double delta=l?.02:.001;
         y[(i/10)%2][l]=nearbyint((real.x[l?4:0]+noise[(i/10)*2+l]*std[l])/delta)*delta;
       }
     }
   }
   if(m==0||m==1||k==9)continue;
   if(m==5){
     for(int z=0;z<2;z++){
       for(int i=20*k;i<20*(k+1);i++){
         known[z].tick(teacher,c,path,i,2*z-1,2);
         if(i%10==9)logw[z]+=logmeasure(known[z].x,y[(i/10)%2],std);
       }
       for(int j=z+2;j<64;j+=2)logw[j]=logw[z];
     }
   }else for(int j=0;j<64;j++){
     auto x=node->s[j];Plant a=plant(par+16*(j/2));
     for(int i=20*k;i<20*(k+1);i++){
        x.tick(a,c,path,i,2*(j%2)-1,2);
        if(i%10==9)logw[j]+=logmeasure(x.x,y[(i/10)%2],std);
     }
   }
  }
  r[0]=real.cost();r[1]=1000*sqrt(real.ee/200);r[2]=real.ip;r[3]=real.tp;
  r[4]=real.sat/200;r[5]=1000*real.x[2];r[6]=real.x[4];r[7]=real.x[0];
 }
}
"""
LIB=ROOT/("loop_"+hashlib.sha256(SRC.encode()).hexdigest()[:16]+".so")
def build():
    if not LIB.exists():
        v=LIB.with_suffix("."+str(os.getpid())+".part")
        subprocess.run(["g++","-O3","-std=c++17","-ffp-contract=off","-shared","-fPIC","-x","c++","-","-o",str(v)],
                       input=SRC,text=True,check=True)
        v.replace(LIB)
def signature():return np.array([sha(Path(__file__)),*net.sources(),*[sha(net.modelpath(s,"joint")) for s in SEEDS],
                                 sha(p.BASE/"score/temperature.json")])
@t.inference_mode()
def prepare(tag):
    seed,n=TAGS[tag]
    sig=signature();f=ROOT/(tag+"_history.npz")
    if f.exists():
        with np.load(f) as h:check(np.array_equal(h['sig'],sig),"hist")
        return
    net.init("cuda",3601);p.build()
    nets=[net.freeze(s,"joint") for s in SEEDS]
    cal=json.loads((p.BASE/"score/temperature.json").read_text())["rows"]
    rows=[]
    for i in range(0,n,16):
        par,cmd,task=p.design(seed,i,16)
        teacher=par.copy()
        if tag=="offset":teacher[:,:,1]*=1.35;teacher[:,:,2]*=.84;teacher[:,:,12]+=1
        hh=p.simulate(teacher,cmd,4)[0]
        lh=p.simulate(par,cmd,2)[0]
        v=probe.query(par,cmd)
        z=dict(task=task,refh=hh,refpost=np.zeros((16,32,3,4,2)))
        weights=[]
        for ch in ("clean","coarse"):
            true,y,_,sd=inf.observe(z,seed,i,ch)
            robust=(-2*np.log1p(((lh-y[:,None])/sd)**2/3)).sum((-1,-2))
            prior=np.stack([robust]*9,1)
            prior[:,5]=0.
            args=[t.as_tensor(x,dtype=t.float32,device='cuda') for x in (cmd[:,:24],lh,v,y,np.tile(sd,(16,1)))]
            for l,(s,model) in enumerate(zip(SEEDS,nets)):
                prior[:,6+l]=model(*args).cpu().numpy()/cal[f"joint_{s}"]["T"]
            weights.append(prior)
        actual=teacher[np.arange(16),true]
        noise=np.random.default_rng([seed,i,957]).normal(size=(16,20,2))
        rows.append((par,cmd,actual,np.stack(weights,1),noise))
    check(np.array_equal(sig,signature()),"source")
    save(f,sig=sig,**dict(zip(("par","cmd","actual","weights","noise"),map(np.concatenate,zip(*rows)))))
    print("ready",tag,flush=True)

def replay(plant,cmd,row,sg):
    # Independent path replay after scoring. No control cost can use this trajectory.
    ref=cmd.copy()
    ref[24:44]+=np.repeat(row[18:],2)*cmd[44]
    packed=np.broadcast_to(plant,(1,32,16))
    out=p.simulate(packed,ref[None],4)[-1][0,0,4,sg]
    np.testing.assert_allclose(out[[1,2,3,4]],row[[2,3,4,5]],rtol=1e-9,atol=1e-9)
def drive(i):
    f=ROOT/f"{TAG}_{i:04d}.npz"
    if f.exists():
        with np.load(f) as u:check(np.array_equal(u['sig'],STAMP),"resume")
        return
    func=ct.CDLL(str(LIB)).trial
    func.argtypes=[ct.c_void_p]*7;func.restype=None
    data=[]
    for j in range(i,i+8):
        cases=[]
        for b,ch in enumerate(("clean","coarse")):
            out=np.zeros((9,2,28),float)
            args=[BANK["par"][j],BANK["cmd"][j],BANK["actual"][j],BANK["weights"][j,b],
                  np.array(inf.CHANNELS[ch]),BANK["noise"][j],out]
            check(all(x.flags.c_contiguous and x.dtype==np.float64 for x in args),"ABI")
            func(*[x.ctypes.data for x in args])
            check(np.isfinite(out).all() and np.isin(out[:,:,18:],[-1,0,1]).all(),"outputs")
            np.testing.assert_array_equal(out[:,0,18:22],out[:,1,18:22])
            np.testing.assert_array_equal(out[1,:,18],out[2,:,18])
            np.testing.assert_allclose(out[:,:,0],out[:,:,1]+2*(out[:,:,2]+out[:,:,3]))
            if j<8:
                for m in range(9):replay(args[2],args[1],out[m,j%2],j%2)
            cases.append(out)
        data.append(cases)
    save(f,sig=STAMP,rows=np.asarray(data))

def run(tag):
    global TAG,STAMP,BANK
    TAG=tag
    f=ROOT/(tag+"_history.npz")
    with np.load(f) as a:
        check(np.array_equal(a["sig"],signature()),"weights")
        BANK={k:a[k] for k in a if k!="sig"}
    STAMP=np.append(signature(),sha(f))
    jobs=range(0,TAGS[tag][1],8)
    with ProcessPoolExecutor(int(os.getenv('AS_WORKERS',19))) as pool:
        for k,_ in enumerate(pool.map(drive,jobs)):
            if k%12==0:print(tag,k+1,len(jobs),flush=True)
if __name__=="__main__":
    verify();build();p.build()
    for tag in sys.argv[2:]:
        (prepare if sys.argv[1]=="prepare" else run)(tag)
