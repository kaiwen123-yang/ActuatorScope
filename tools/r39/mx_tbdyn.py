"""Four-way wire attribution on the recorded U actions; the hybrids are score-only."""
from mx_tbwire import (WFILES,DIR,TOP,Task,POP,result,verify,Path,os,tag,np,export,TYPES)
def loadset(pop):
    rows=[]
    for r,i in pop:
        with np.load(verify(DIR/"tbwire"/tag(r,i))/"cross.npz")as f:
            if "ctx"not in f:continue
            ix=f["ctx"]
            rows.append(dict(subject=np.full(len(ix),r*1000+i),parent=np.full(len(ix),i),stage=f["old_stage"][ix],
                            base=f["old_ref"][ix],h=f["old_h"][ix],rep=f["old_rep"][ix],
                            **{k:f[k]for k in ("role","times","output","by1","by5","cross","quad","max_tau","max_current")}))
    return {k:np.concatenate([r[k]for r in rows])for k in rows[0]}
def compute(d):
    out=[];events=[];summary=[];hi5=[]
    b=d["base"];full=d["output"]
    changed=full-b;relative=full>1.05*b+1.e-7
    high=relative.any(1);role=d["role"]
    s=d["stage"];i=d["parent"];ids=d["subject"]
    delta=changed[:,6]
    error=abs((full[:,6]**2-b[:,6]**2)-(d["cross"]+d["quad"]))
    assert error.max()<2.e-13
    times=d["times"]
    old=d["base"][:,6];one=d["by1"][:,6];five=d["by5"][:,6]
    e1=one-old;e5=five-old
    inter=delta-e1-e5;av1=e1+.5*inter;av5=e5+.5*inter
    assert np.allclose(av1+av5,delta,rtol=0.,atol=1.e-13)
    def count(a):return int(a.sum())
    for stage,group in (("early",s==0),("later",s==1),("both",s>=0)):
        for nm,select in (("all",i>=0),("seen",i%4<2),("unseen",i%4>=2)):
            for label,ls in [(name,role==k)for k,name in enumerate(TYPES)if k]+[("tried",role<=3)]:
                mask=group&select&ls
                if not mask.any():continue
                key=dict(stage=stage,group=nm,source=label)
                a=mask
                for population,active in (("all",a),("high",a&high),("J1shaft",a&relative[:,6])):
                    if not active.any():continue
                    def c(q):return count(q&active)
                    def ma(v):return float(np.mean(abs(v[active]))*1000.)
                    out.append(dict(**key,subset=population,n=c(active),systems=len(set(ids[active])),
                      any_high=c(high),J1_high=c(relative[:,::6].any(1)),J6_high=c(relative[:,5::6].any(1)),
                      J1_RMS=c(relative[:,6]),J1_peak=c(relative[:,18]),J1_Ipeak=c(relative[:,12]),
                      first_only_RMS=c(one>1.05*old+1.e-7),others_only_RMS=c(five>1.05*old+1.e-7),
                      others_only_any_J1=c((d["by5"][:,::6]>1.05*b[:,::6]+1.e-7).any(1)),
                      first_only_any_J1=c((d["by1"][:,::6]>1.05*b[:,::6]+1.e-7).any(1)),
                      J1_torque_change_abs_mNm=ma(delta),one_mNm=ma(e1),five_mNm=ma(e5),interaction_mNm=ma(inter),
                      first_attributed_mNm=ma(av1),others_attributed_mNm=ma(av5),
                      first_dominant=c(abs(av1)>abs(av5)),quad_exceeds_cross=c(d["quad"]>abs(d["cross"])),
                      cross_negative=c(d["cross"]<0.),peak_time_changed=c(times[:,7]!=times[:,8]),
                      shaft_before_first=c((times[:,4]>=0)&((times[:,1]<0)|(times[:,4]<times[:,1]))),
                      first_load_before_shaper=c((times[:,4]>=0)&((times[:,2]<0)|(times[:,4]<times[:,2])))))
                    for j,k in enumerate(("wire","wire1","shaper1","current1","shaft1","rotorReversal1","anyCap","peak1","oldPeak1")):
                        t=times[active,j];valid=t>=0
                        p=np.percentile(t[valid],[5,50,95])if valid.any()else [""]*3
                        events.append(dict(**key,subset=population,event=k,n=len(t),occurrences=count(valid),
                                           q05_ms=p[0],q50_ms=p[1],q95_ms=p[2]))
    for subject in sorted(set(ids)):
        a=(ids==subject)&(s==0)&(role==1);a5=a&high
        summary.append(dict(root=subject//1000,parent=subject%1000,changed=count(a),over5=count(a5),
             retained_above5_without_first=count(a5&(d["by5"]>1.05*b+1.e-7).any(1)),
             retained_above5_only_first=count(a5&(d["by1"]>1.05*b+1.e-7).any(1))))
        for j in np.flatnonzero(a5):
            hi5.append(dict(root=subject//1000,parent=subject%1000,h=d["h"][j],rep=d["rep"][j],
                before_mNm=old[j]*1.e3,after_mNm=full[j,6]*1.e3,onlyJ1_mNm=one[j]*1.e3,onlyrest_mNm=five[j]*1.e3,
                Imax_delta_mA=d["max_current"][j]*1.e3,Tmax_delta_mNm=d["max_tau"][j]*1.e3,
                J1_cross_mNm2=d["cross"][j]*1.e6,J1_square_mNm2=d["quad"][j]*1.e6,
                peak_i1=int(relative[j,12]),rms_t1=int(relative[j,6]),peak_t1=int(relative[j,18])))
    return dict(effects=out,times=events,parents=summary,high=hi5),float(error.max())
def plan():
    f=WFILES+("mx_tbdyn.py",DIR/"tbwire/summary/done.json",*(DIR/"tbwire"/tag(r,i)/"done.json"for r,i in POP))
    return {"summary":Task("mx_tbdyn.py",files=f)}
if __name__=="__main__":
    data=loadset(POP);d,gap=compute(data)
    assert len(d["high"])==32 and len(data["role"])==11817 and sum(x["changed"]for x in d["parents"])==833
    for k,v in d.items():export(Path(os.environ["MX_OUT"])/(k+".csv"),v)
    result(dict(n=len(data["role"]),subjects=len(d["parents"]),high=len(d["high"]),gap=gap))
