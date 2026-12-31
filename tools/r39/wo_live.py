"""One tick of the causal sensor for a single controller. All three fitted initializations run together."""
from mx_wofit import (SEEDS,KINDS,F,load,data,design,features,torch,np,DIR,verify,key)
from mx_wopackets import request
from scipy.special import expit
S=F+("wo_live.py","mx_wofit.py",DIR/"wofit/summary/done.json",
      *tuple(DIR/"wofit"/key(k,j)/"done.json"for k in KINDS for j in SEEDS))
class Stream:
    def __init__(self,k,models=None):
        ms=load(k)if models is None else models
        states=[m.state_dict()for m,v in ms]
        self.kind=k;self.s=ms[0][1];self.r=request().astype("f")
        assert all(np.array_equal(s[i],self.s[i])for m,s in ms for i in self.s)
        self.p={i:np.stack([v[i].numpy()for v in states])for i in states[0]}
        self.n=len(ms);self.reset()
    def reset(self):
        self.mem=np.zeros((self.n,1,64),"f");self.residual=np.zeros((self.n,26),"f")
        self.t=0
    def linear(self,key,x):
        w=self.p[key+".weight"];b=self.p[key+".bias"]
        return x@w.transpose(0,2,1)+b[:,None]
    def block(self,key,x):
        z=self.linear(key+".0",x)
        return self.linear(key+".2",z*expit(z))
    def cell(self,x):
        p=self.p
        def view(t,q):
            y=q@p["hist.weight_"+t+"_l0"].transpose(0,2,1)+p["hist.bias_"+t+"_l0"][:,None]
            return np.split(y,3,axis=-1)
        ar,az,an=view("ih",x);br,bz,bn=view("hh",self.mem)
        r=expit(ar+br);z=expit(az+bz);h=np.tanh(an+r*bn)
        self.mem=(1.-z)*h+z*self.mem
        return self.mem
    def tick(self,obs,memory,cmd):
        t=self.t;assert 0<=t<64
        a=np.asarray(obs,dtype="f");u=np.asarray(cmd,dtype="f")
        x=a[6:].reshape(6,10)
        if not t:
            self.first=u.copy();self.last=u.copy();self.d1=np.zeros(6,"f");self.d2=self.d1
        c=np.concatenate((x,np.stack([self.last-self.first,self.d1,self.d2],1)),1)
        step=u-self.last
        h=np.concatenate((a[:6],np.asarray(memory,dtype="f"),self.r[t]))
        self.t+=1;self.d2=self.d1;self.d1=step;self.last=u.copy()
        anchor=np.concatenate([a[:1],x[:,2],x[:,3],a[:1],x[:,0],x[:,3]])
        norm=lambda v,k:np.clip((v-self.s[k+"0"])/self.s[k+"1"],-6.,6.).astype("f")
        j=norm(c,"axis");b=norm(h,"summary");m=norm(step[:,None],"tick")
        if self.kind=="nocommand":j[:,10:]=0.;m.fill(0.)
        head=self.block("axis",j)
        context=np.concatenate((np.broadcast_to(b,(self.n,len(b))),head.mean(1)),1)
        z=self.block("summary",context[:,None])
        if self.kind!="instant":z=self.cell(z)
        r=np.concatenate((head,np.broadcast_to(z,(self.n,6,64))),2)
        def pack(v):
            a=v.reshape(self.n,6,3,3).transpose(0,2,1,3)
            return np.concatenate((a[...,0].mean(-1,keepdims=True),a[...,1],a[...,2]),2)
        full=np.concatenate((r,np.broadcast_to(m,(self.n,6,1))),2)
        v,d,g=np.concatenate((pack(self.block("current",r)),pack(self.block("response",full))),2).transpose(1,0,2)
        w=.94*expit(g)if self.kind not in ("instant","direct")else 0.
        self.residual=(1.-w)*v+w*(self.residual+d)
        return anchor+self.p["unit"]*self.residual
    def play(self,obs,memory,cmd):
        self.reset()
        return np.stack([self.tick(*v)for v in zip(obs,memory,cmd)],1)
