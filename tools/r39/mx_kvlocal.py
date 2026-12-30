"""Restrict the history pathway to joint-invariant features in follow-up NAD development tests."""
import mx_kvomx as base
from mx_kvomx import torch,nn,Task,DIR,verify_graph,Path,os,sys
from dataclasses import replace
KINDS=("pooled","pooled_odd","limited","gate_only","no_environment")
FILES=base.KFILES+("mx_kvomx.py",DIR/"kvomx/summary/done.json")
class History(base.Shared):
    def __init__(self,name,coef):
        super().__init__(name,coef)
        self.joint=nn.GRU(3,32,batch_first=True)
        self.fix=nn.Sequential(nn.Linear(32+32+10,48),nn.SiLU(),nn.Linear(48,3))
        m=torch.ones(60);m[20:30]=0.
        self.register_buffer("mask",m)
    def forward(self,x,history,P):
        ids=self.eye[None].expand(x.shape[0],-1,-1)*0.
        pos=self.local(torch.cat((x,ids),-1)).squeeze(-1)
        neg=self.local(torch.cat((-x,ids),-1)).squeeze(-1)
        b=x@self.coef+(.12*(pos-neg)if self.name=="pooled_odd"else .24*pos)
        # Slots normalize the same current, velocity and position-error inputs as KV1.
        if self.name=="no_environment":
            seq,_=self.gru(self.pre(history*self.mask))
            h=self.read(torch.cat((seq[:,-1],seq.mean(1),x.flatten(1)),-1))
            gain,shift,gate=h[:,:4],h[:,4:8],h[:,8:9]
        else:
            a=torch.stack((history[:,:,10:14],history[:,:,15:19],history[:,:,31:35]),-1)
            n=a.shape[0]
            y,_=self.joint(a.transpose(1,2).reshape(n*4,9,3))
            u=y[:,-1].reshape(n,4,32)
            pool=u.mean(1,keepdim=True).expand_as(u)
            val=self.fix(torch.cat((u,pool,x),-1))
            gain,shift,gate=val[...,0],val[...,1],val[...,2].mean(-1,keepdim=True)
        scale=.25 if self.name=="limited"else 1.
        if self.name=="gate_only":scale=0.
        tau=(b+scale*(.4*torch.tanh(gain)*b+.075*torch.tanh(shift)))*torch.sigmoid(gate)
        return (P@tau.unsqueeze(-1)).squeeze(-1),tau,gate,b

def use():
    base.Shared=History;base.NAMES=KINDS
def plan():
    use();verify_graph("kvomx",True)
    return {k:replace(t,script="mx_kvlocal.py",files=FILES if t.gpu else ())for k,t in base.plan().items()}
if __name__=="__main__":
    use()
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="fit":base.fit(sys.argv[2],sys.argv[3],int(sys.argv[4]),out)
    elif key=="predict":base.predict(sys.argv[2],out)
    else:
        # Use a fixed set of within-panel comparisons for these five follow-up variants.
        from jx_omx import manifest,get_split,export
        from mx_jxomxscore import metric,FIELDS
        from mx_jxomxaxis import breakdown
        from mx_flow import dep,result
        import numpy as np,json
        d,t=get_split("dev");ids=d["rec"]
        data={k:dict(np.load(dep("predict_"+k)/"estimates.npz"))for k in base.SH_FOLDS}
        rows=[];trial=[];summary=[];diff=[]
        fields=FIELDS+("magnitude_mse_N2","direction_cost_N2","vector_mse_N2")
        for panel in ("represented","unseen_axis"):
            keep={}
            for name in KINDS:
                groups=[]
                for i in range(96,102):
                    direction=manifest()[i].split("/")[-3]
                    axis="all"if panel=="represented"else direction.split("_")[1]
                    values=[]
                    for s,a in zip(base.SEEDS,data[axis][name]):
                        y=t["force"][ids==i];p=a[ids==i].astype(float)
                        v=np.r_[metric(y,p,a[ids==i+6].astype(float)),breakdown(y,p)]
                        values.append(v)
                        trial.append(dict(panel=panel,method=name,direction=direction,seed=s,**dict(zip(fields,v))))
                    rows.append(dict(panel=panel,method=name,direction=direction,**dict(zip(fields,np.mean(values,0)))))
                    groups.append(values)
                mat=np.array(groups);keep[name]=mat.mean(1);by=mat.mean(0)[:,0]
                summary.append(dict(panel=panel,method=name,n=6,min_seed=by.min(),max_seed=by.max(),
                               **dict(zip(fields,mat.mean((0,1))))))
            for ref in KINDS[1:]:
                v=(keep["pooled"]-keep[ref])[:,0]
                diff.append(dict(panel=panel,method="pooled",reference=ref,n=len(v),delta=v.mean(),lower=int((v<0).sum())))
        for k,r in (("summary",summary),("detail",rows),("seeds",trial),("pairs",diff)):export(out/(k+".csv"),r)
        result(dict(fits=len(KINDS)*len(base.SEEDS)*len(base.SH_FOLDS),steps=base.STEPS,seeds=base.SEEDS,
               frames=int((~t["free"]).sum()),max_gap=max(json.loads((dep("predict_"+k)/"result.json").read_text())["max_packet_gap"]for k in base.SH_FOLDS)))
