"""Audit event prevalence, alert lead, effective actions and within-tape actuator indices."""
from mx_dxtether import *
def plan():
    verify_graph("dxtether",True)
    return {"summary":Task("mx_dxtethercheck.py",files=PULLFILES+("mx_dxtether.py",DIR/"dxtether/summary/done.json"))}

def inspect(out):
    rows=[];pre=[];axes=[];chosen=[];before=[]
    for i in range(N_T):
        v=dict(np.load(verify(DIR/"dxtether"/f"real{i//T_B*T_B}",False)/f"actual{i}.npz"))
        pred=dict(np.load(verify(DIR/"dxtether"/f"seal{i//T_B*T_B}",False)/f"m{i}.npz"))
        eligible=(v["load"][:,0,0]>=LEVEL).all()
        axes.append([int(v["bottleneck"][0,0,0]),eligible,int(v["onset"][0,0,0])-ACH])
        selected=v["selected"]
        np.testing.assert_array_equal(selected,pred["chosen"])
        chosen.append(selected)
        score=examine(v)
        before.append(v["pre"])
        pre.append([score["controlled"].any(),score["with_release"].any()])
        tab=[]
        for j,k in enumerate(DECISIONS):
            a=selected[j]
            record=dict(below=(v["load"][:,a,0]<LEVEL).all(),
                 clear=(v["saturated"][:,a,0]==0).all(),reduced=score["load_relief"][a],
                 force_lost=score["tension_loss"][a],held=score["controlled"][a],
                 exit=score["with_release"][a],changed=a!=0,fixed_sat=(v["saturated"][:,0,0]>0).any())
            tab.append(record)
        rows.append(pack(tab))
    axis,event,lead=np.array(axes).T
    masks={"all":np.ones(N_T,dtype=bool),"risk":event==1,"none":event==0}
    x=pack(rows);p=np.array(pre);choices=np.stack(chosen)
    cases=[];dist=[]
    for label,mask in masks.items():
        n=int(mask.sum())
        for j,k in enumerate(DECISIONS):
            values={key:int(v[mask,j].sum())for key,v in x.items()}
            mask_sat=mask&x["fixed_sat"][:,j]
            values["resolved_saturation"]=int(x["clear"][mask_sat,j].sum())
            values["introduced_saturation"]=int(sum(~x["clear"][mask&~x["fixed_sat"][:,j],j]))
            cases.append(dict(group=label,controller=k,parents=n,**values,possible=int(p[mask,0].sum()),
                              possible_exit=int(p[mask,1].sum())))
        for j in range(6):dist.append(dict(group=label,axis=j+1,count=int(np.sum(axis[mask]==j)),n=n))
    export(out/"audit.csv",cases);export(out/"axes.csv",dist)
    risk=event==1
    result(dict(n=N_T,events=int(risk.sum()),different_neural_physics=int(np.sum(choices[:,4]!=choices[:,5])),
                lead_ms=np.quantile(lead[risk],[0.,.05,.5,.95,1.]).tolist(),
                prior_peak_ratio=float(np.stack(before)[:,:2].max()),dominant_axis=int(np.bincount(axis[risk]).argmax()+1)))
if __name__=="__main__":inspect(Path(os.environ["MX_OUT"]))
