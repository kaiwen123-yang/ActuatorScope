"""Arithmetic self-review of a pinned snapshot, independent of the planners' score routines.
Read-only. Use --public for the public tables alone or set RUN to include existing controlled traces.
"""
import argparse
from collections import Counter,defaultdict
import csv
import decimal
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp

REPO=Path(__file__).resolve().parents[2]
UNITS=(math.pi/1800,math.pi/252,.01)
EPS=1.e-7
KINDS=("standard","variable","unknown","jitter")
KEYS=("gain_mrad","eligible_mrad","violate","harm","trigger")
PRICES=("sample_peak_A","sample_rms_A","sample_peak_Nm","sample_rms_Nm",
        "whole_peak_A","whole_rms_A","whole_peak_Nm","whole_rms_Nm",
        "grid_peak_A","grid_rms_A","grid_peak_Nm","grid_rms_Nm")
SCALES={"program":"U","memory":"M"}


def digest(f):
    with f.open("rb")as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(f):
    return json.loads(f.read_text())


def git(*args):
    return sp.check_output(["git",*args],cwd=REPO)


class Audit:
    def __init__(self,ref):
        assert __debug__ and (ref=="HEAD"or re.fullmatch("[a-f0-9]{40}",ref))
        self.rev=git("rev-parse","--verify",ref+"^{commit}").decode().strip()
        self.hashes={}
        self.n=0
        self.big=0.

    @lru_cache(None)
    def rows(self,name):
        assert re.fullmatch("[a-z0-9_]+",name)
        b=git("show",self.rev+":experiments/r38/"+name+".csv")
        self.hashes[name]=hashlib.sha256(b).hexdigest()
        return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))

    def near(self,x,y,tol=1.e-9):
        gap=abs(float(x)-float(y))
        assert math.isfinite(gap)and gap<=tol,(x,y,gap,tol)
        self.n+=1
        self.big=max(self.big,gap)

    def certificate(self):
        # Recompute directly with positive decimal products, independent of prior log accumulation.
        def evaluate(row,level):
            f,a,n=int(row["failures"]),int(row["triggers"]),int(row["parents"])
            assert 0<=f<=a<=n==1024
            with decimal.localcontext()as ctx:
                ctx.prec=60
                D=decimal.Decimal
                e=sum((D(q)/20)**f*((100-D(q))/80)**(a-f)for q in (1,4,8,12,16))/5
                loge=float(e.ln())
            low=max(0.,a/n-math.sqrt(math.log(1./level)/(2*n)))
            self.near(row["log_e"],loge)
            self.near(row["lower"],low)
            self.near(row["coverage"],a/n)
            self.near(row["level"],level)
            self.near(row["required"],-math.log(level))
            if a:
                self.near(row["risk"],f/a)
            passed=int(low>.10 and loge>=-math.log(level))
            if row["accepted"]!="":
                assert passed==int(row["accepted"])
            return passed
        fits=self.rows("policy_cal")
        held=self.rows("policy_review")
        assert len(fits)==len(held)==76
        allowed=defaultdict(list)
        for q in fits:
            if evaluate(q,.05/152):
                allowed[q["lag"],q["rule"]].append(float(q["eligible_mrad"]))
        choices={}
        for lag in ("4","1"):
            scores=[(min(x),name)for (h,name),x in allowed.items() if lag==h and len(x)==2]
            choices[lag]=max(scores)[1]
        verified=0
        for r in held:
            ok=evaluate(r,.05/8)
            chosen=choices[r["lag"]]==r["rule"]
            if chosen:
                assert ok and int(r["selected"])==1
                verified+=1
            else:
                assert int(r["selected"])==0
        assert verified==4
        return dict(calibration_rows=len(fits),review_rows=len(held),chosen=choices,matched=verified)

    def contrasts(self,stage):
        energy=self.rows(stage+"_energy")
        for r in energy:
            v,w,b,c=[float(r[x])for x in ("true_mean_square","estimated_mean_square","cross","residual_mean_square")]
            self.near(v+w-2*b,c)
            self.near(2*b-w,r["delta_mean_square"])
            if r["relative_improvement"]:
                self.near(float(r["relative_improvement"]),1.-c/v)
            if r["cosine"]:
                assert abs(float(r["cosine"]))<=1.+1.e-10
                self.near(float(r["cosine"]),b/math.sqrt(v*w))
        totals={}
        core="drive" if stage=="program"else "memory"
        families={"primary":1120,"old":448,"interaction":240,"force":120,"zero":24}
        if stage=="program":
            families["override"]=448
        for k,n in families.items():
            a=self.rows(stage+"_"+k)
            assert len(a)==n
            status=Counter()
            for r in a:
                assert int(r["parents"])==512 and int(r["family"])==n
                lo,hi,d=float(r["low"]),float(r["high"]),float(r["gain"])
                self.near(d,float(r["other"])-float(r[core]))
                self.near(d,(lo+hi)*.5)
                self.near(d,math.fsum(float(r[f"seed{j}"])for j in (1,2,3))/3)
                assert int(r["positive"])==(lo>0) and int(r["negative"])==(hi<0)
                status["positive" if lo>0 else "negative"if hi<0 else "unclear"]+=1
            totals[k]=dict(status)
        return dict(energy=len(energy),paired=totals)

    def declared(self,stage):
        ctrl=self.rows(stage+"_control")
        assert len(ctrl)==(448 if stage=="program"else 256)
        key="prefix_"+SCALES[stage].lower()
        corrected=self.rows(key+"_corrected")
        updates=self.rows(key+"_paired")
        replacement={(r["group"],r["profile"],"direction",r["reference"],r["metric"]):r for r in updates}
        rows={(r["group"],r["profile"],r["rule"],r["model"]):r for r in ctrl}
        core="drive"if stage=="program"else "memory"
        assert len(rows)==len(ctrl)
        z={(r["group"],r["profile"],"direction",r["method"]):r for r in corrected}
        assert len(updates)==5*len(z)==len(replacement)
        for entry,previous in rows.items():
            if entry in z:
                self.near(previous["gain_mrad"],z[entry]["original_gain"])
                self.near(previous["eligible_mrad"],z[entry]["original_eligible"])
            for r in ([previous,z[entry]]if entry in z else [previous]):
                n=int(r["parents"])
                assert n==512 and int(r["actual_triggers"])<=n
                self.near(float(r["trigger"])*n,int(r["actual_triggers"]))
                if r["rate"]:
                    self.near(r["rate"],int(r["bad_triggers"])/int(r["actual_triggers"]))
        tables=("sample","native","guard","control_old")if stage=="program"else ("sample","updates","guard")
        counts=Counter()
        matched=0
        original={}
        for section in tables:
            for r in self.rows(stage+"_"+section):
                base=(r["group"],r["profile"],r["rule"])
                method=r["reference"]
                item=base+(method,)
                k=r["metric"]
                flag=item+(k,)
                assert flag not in original and k in KEYS
                original[flag]=r
                if flag in replacement:
                    matched+=1
                    self.near(r["benefit"],replacement[flag]["previous"])
                    r=replacement[flag]
                left,right=rows[base+(core,)],z.get(item,rows[item])
                self.near(r[core],left[k])
                self.near(r["other"],right[k])
                sign=-1. if k in ("harm","violate") else 1.
                self.near(r["benefit"],sign*(float(left[k])-float(right[k])))
                self.near(r["benefit"],.5*(float(r["low"])+float(r["high"])))
                assert (float(r["low"])>0)==int(r["positive"])
                assert (float(r["high"])<0)==int(r["negative"])
                counts["positive" if int(r["positive"])else "negative"if int(r["negative"])else "unclear"]+=1
        assert matched==len(replacement) and sum(counts.values())==(1920 if stage=="program"else 1120)
        return dict(original_rows=len(ctrl),replaced=len(corrected),paired_corrections=matched,
                      effective_pairs=dict(counts)),rows,z,original,replacement

    def public(self,stage):
        return dict(trajectory=self.contrasts(stage),controls=self.declared(stage)[0])

    def raw(self,stage):
        import numpy as np
        from scipy.stats import t
        # Only the common simulated physical plant is shared. No model or policy selection functions used.
        from program_data38 import simulate
        place=Path(os.environ["RUN"]).resolve()/"r38"
        base=place/stage
        folder=base/("input"if stage=="program"else "data")
        ctrl=base/"control"
        original=read(ctrl/"locked.json")
        revision=place/"numeric"
        latest=read(revision/(SCALES[stage]+"_frozen.json"))
        corrected_folder=SCALES[stage]
        _,rows,replaced,comparisons,paired=self.declared(stage)
        leaders="drive"if stage=="program"else "memory"
        by_tag=sorted({r[0]for r in rows})
        results={}
        count=examples=0
        peak=0.
        load=lambda f:np.load(f,allow_pickle=False)
        for tag in by_tag:
            f=folder/(tag+".json")
            for part in ("visible","gold"):
                p=folder/(tag+"."+part+".npz")
                assert digest(p)==read(f)[part]
            with load(folder/(tag+".visible.npz"))as v,load(folder/(tag+".gold.npz"))as h:
                for i,profile in enumerate(KINDS):
                    target=v["ref"][i,:,:20].astype("d")
                    first=v["packet"][i,:,-1]
                    cmd=v["cmd"][i,:,-1]
                    past=h["past"][i].astype("d")
                    noise=h["noise"][i,:,:20]
                    n=len(first)
                    assert n==1024
                    unit=np.array(UNITS)
                    def issue(y,j,last,d):
                        r=target[:,j]+.15*(target[:,j]-y[:,0])-.004*y[:,1]+d
                        return np.clip(np.clip(r,last-.047,last+.047),-.15,.15)
                    # Execute only the original dev for the denominator, independently of saved scores.
                    plant=h["z"][i]
                    x=h["x"][i]
                    y,last=first,cmd
                    baseline=[]
                    for tick in range(20):
                        q=issue(y,tick,last,0.)
                        x,b,grid,_=simulate(profile,plant,q[:,None],x,last,160+tick,grid=True)
                        baseline.append(np.column_stack((q,b[:,0,:6],grid[:,0])))
                        y=np.rint((b[:,0,:3]+noise[:,tick])/unit)*unit
                        last=q
                    dev=np.stack(baseline,axis=1)
                    def events(b):
                        rms=lambda z:np.sqrt(np.sum(z*z,1)/z.shape[1])
                        parts=[1.e3*rms(b[:,:,4]-target)]
                        for whole in (False,True):
                            for col in (6,5):
                                temp=b[:,:,col]
                                if whole:
                                    temp=np.column_stack((past[:,:,col-1],temp))
                                parts.extend((np.max(np.abs(temp),axis=1),rms(temp)))
                        for col in (7,9):
                            parts.extend((b[:,:,col].max(1),np.sqrt(b[:,:,col+1].sum(1)/20.)))
                        return np.column_stack(parts)
                    old=events(dev)
                    for index,initial in rows.items():
                        if index[:2]!=(tag,profile):
                            continue
                        _,_,menu,model=index
                        for correction in ([False,True]if index in replaced else [False]):
                            stem=f"{model}_{tag}_{profile}"
                            if correction:
                                f=revision/(corrected_folder+"_"+stem+".npz")
                                check=latest
                                key="sha"
                            else:
                                part=ctrl/f"{menu}_{model}.json"
                                assert digest(part)==original["files"][part.name]
                                f=ctrl/(menu+"_"+stem+".npz")
                                check=read(part)
                                key="hash"if stage=="program"else "passage"
                            stamp=f.with_suffix(".json")
                            assert digest(stamp)==check["files"][stamp.name] and digest(f)==read(stamp)[key]
                            with load(f)as pak:
                                raw=pak["trace"]
                                schedule=pak["plans"]
                                # Each later commitment keeps the entire already-issued portion and one queued tick.
                                prefix=np.zeros((n,20))
                                for j,cut in enumerate((1,5,9,13)):
                                    np.testing.assert_array_equal(schedule[:,j,:cut],prefix[:,:cut])
                                    prefix=schedule[:,j]
                                seen=np.rint((raw[:,:,1:4]+noise)/unit)*unit
                                expected=np.stack([issue(first if j==0 else seen[:,j-1],j,
                                       cmd if j==0 else raw[:,j-1,0],prefix[:,j])for j in range(20)],1)
                                gap=np.max(abs(expected-raw[:,:,0]))
                                peak=max(peak,float(gap))
                                assert gap<1.e-12
                            delta=events(raw)-old
                            changed=np.max(abs(raw[:,:,0]-dev[:,:,0]),axis=1)>EPS
                            bad=(delta[:,1:]>EPS).any(1)
                            gain=-delta[:,0]
                            both=lambda z:z.reshape(-1,2).mean(1)
                            anyarm=lambda z:z.reshape(-1,2).max(1).astype(float)
                            vals=dict(gain_mrad=both(gain),eligible_mrad=both(gain*(~bad)),violate=anyarm(bad),
                                    trigger=anyarm(changed),harm=anyarm(gain < -EPS))
                            report=replaced[index]if correction else initial
                            for name in KEYS:
                                self.near(vals[name].mean(),report[name])
                            self.near(anyarm(bad&changed).sum(),report["bad_triggers"])
                            self.near(np.sort(vals["gain_mrad"])[:26].mean(),report["tail_mrad"])
                            self.near(vals["gain_mrad"].min(),report["worst_mrad"])
                            if not correction:
                                for col,name in enumerate(PRICES,1):
                                    self.near(delta[:,col].mean(),report[name])
                            results[index,correction]=vals
                            count+=1
                            examples+=len(raw)
        for table,corrected in ((comparisons,False),(paired,True)):
            for label,z in table.items():
                group,profile,menu,other,k=label
                a=results[(group,profile,menu,leaders),False][k]
                b=results[(group,profile,menu,other),corrected][k]
                diff=(a-b)*(-1. if k in ("violate","harm")else 1.)
                lo,hi=t.interval(1-.05/int(z["family"]),len(a)-1) if diff.std()>0 else (0.,0.)
                self.near(z["low"],diff.mean()+lo*diff.std(ddof=1)/np.sqrt(len(a)))
                self.near(z["high"],diff.mean()+hi*diff.std(ddof=1)/np.sqrt(len(a)))
        return dict(cells_including_recalculation=count,trajectories_including_recalculation=examples,
                    issued_commands_checked=examples*20,max_command_delta_rad=peak,original_pairs=len(comparisons),
                    repeated_pairs=len(paired))


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("ref",nargs="?",default="HEAD")
    parser.add_argument("--public",action="store_true")
    parser.add_argument("--program-only",action="store_true")
    args=parser.parse_args()
    a=Audit(args.ref)
    report={"commit":a.rev,"J7":a.certificate()}
    for section in (["program"]if args.program_only else ["program","memory"]):
        report[section]=a.public(section)
        if not args.public:
            report[section]["controlled"]=a.raw(section)
    report.update(numeric_items=a.n,max_numeric_gap=a.big,tables=a.hashes)
    print(json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True))


if __name__=="__main__":
    run()
