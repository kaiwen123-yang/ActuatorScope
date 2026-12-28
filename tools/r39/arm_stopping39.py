"""Arm-level checks of stopping and next-command responses using only development data.

For a held-goal evaluation the future timestamps define the event and label,
not the features. A controller can use this prediction only when a hold is planned.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"tools")]
if "RUN" in os.environ:
    sys.path.insert(0, str(Path(os.environ["RUN"])/"mj"))
from public11.records import ur5
from tools import p11_arm_sim as rig


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(folder, name, rows):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/name).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ridge(x, y, test, lam=.1):
    mean = x.mean(0)
    scale = x.std(0)
    valid = scale > 1.e-8
    z = (x[:, valid]-mean[valid])/scale[valid]
    r = (test[:, valid]-mean[valid])/scale[valid]
    w = np.linalg.solve(z.T@z+len(x)*lam*np.eye(z.shape[1]), z.T@(y-y.mean(0)))
    return np.clip(r, -6., 6.)@w+y.mean(0)


def hold_ranges(t, u, steps):
    cuts = np.r_[0,1+np.flatnonzero(np.max(abs(np.diff(u, axis=0)),axis=1)>1.e-8),len(t)]
    return [(a,b) for a,b in zip(cuts,cuts[1:]) if a>=steps and t[b-1]-t[a]>=.2
            and np.linalg.norm(u[a]-u[a-steps]) > .001]


def measure(info, request, goal, records):
    # No future samples or program ID in an estimator's input.
    t, q, u = records
    if info=="piper":
        ids=np.arange(len(t)-4,len(t))
    else:
        ids=np.searchsorted(t,request-np.arange(10,0,-1)*.020,side="right")-1
    assert ids[0] >= 0 and np.all(t[ids] <= request)
    history = q[ids]
    old = u[ids]
    delta = goal-old[0]
    latest = history[-1]
    v = (history[-1]-history[-3])/(t[ids[-1]]-t[ids[-3]])
    da = (history[-1]-2*history[-2]+history[-3])/(t[ids[-1]]-t[ids[-2]])**2
    local = np.stack((goal-latest, goal-old[-1], delta, np.sign(delta),
                      latest-old[-1], history[-2]-old[-2], history[-3]-old[-3],
                      latest-history[-2], latest-history[0], v, da), axis=1)
    return local, latest


def piper(data, task):
    root = data/"dev108"
    hashes={s.split()[1]:s.split()[0] for s in (root/"SHA256SUMS").read_text().splitlines()}
    with (data/"metrics.tsv").open() as f:
        fam={v["id"]:v["family"] for v in csv.DictReader(f,delimiter="\t")}
    cases, stats = [], []
    lead = {"early4":4,"early2":2}.get(task,0)
    for part, n in (("train",96),("validation",12)):
        raw = sorted((root/part).glob("*/command.npz"))
        assert len(raw)==n
        for path in raw:
            assert sha(path)==hashes[path.relative_to(root).as_posix()]
            name = path.parent.name
            with np.load(path, allow_pickle=False) as d:
                t0 = d["submitted_ns"][0]
                t=(d["t_ns"]-t0)*1.e-9
                sub=(d["submitted_ns"]-t0)*1.e-9
                q,u=d["q_rad"],d["goal_rad"]
                valid=d["valid"].astype(bool)
                seg=d["segment"]
                assert not d["force_valid"].any()
            if task!="next":
                spans=hold_ranges(sub,u,4)
            else:
                spans=[(i,i+1) for i in range(4,len(q))
                       if np.linalg.norm(u[i]-u[i-1])>1.e-6]
            count = 0
            for a,b in spans:
                start=a-lead
                if start<4 or not (valid[start-4:b].all() and seg[start-4]==seg[b-1] and
                        t[start-1]<=sub[start]<t[start] and np.diff(t[start-4:b]).max()<=.075):
                    continue
                features, last=measure("piper",sub[start],u[a],(t[:start],q[:start],u[:start]))
                y=np.median(q[b-3:b], axis=0) if task!="next" else q[a]
                # Preserve a file-level denominator; no raw data are exported.
                cases.append((part, fam[name], name, features, last, u[a], y))
                count+=1
            stats.append((part, fam[name],len(spans),count))
    return cases,stats


def nist(pub):
    checks={a.split()[1]:a.split()[0] for a in (pub/"SHA256SUMS").read_text().splitlines()}
    cases,stats=[],[]
    for rec in ur5(pub/"P11"):
        assert rec.digest==checks["P11/"+rec.key+".csv"]
        t=rec.t-rec.t[0]
        q=rec.q
        u=rec.u
        spans=hold_ranges(t,u,25)
        kept=0
        for a,b in spans:
            if t[a] < .2 or np.max(np.diff(t[a-25:b]))>.032 or np.any(np.diff(t[a-25:b])<=0):
                continue
            features,last=measure("nist",t[a],u[a],(t[:a],q[:a],u[:a]))
            y=np.median(q[b-19:b],axis=0)
            cases.append(("validation",rec.group,rec.key,features,last,u[a],y))
            kept+=1
        stats.append(("validation",rec.group,len(spans),kept))
    assert len(stats)==18
    return cases,stats


class Kinematics:
    def __init__(self,folder):
        self.src=rig.assets(folder,False)
        self.model=rig.model(self.src,0.)
        self.model.dof_armature[:]=0
        self.d=rig.mj.MjData(self.model)
        self.transform=[]
        for name in rig.ORDER:
            j=self.src.find(f"joint[@name='{name}']")
            g=j.find("origin")
            origin=np.fromstring(g.get("xyz"),sep=" ")
            r=Rotation.from_euler("xyz",np.fromstring(g.get("rpy"),sep=" ")).as_matrix()
            axis=np.fromstring(j.find("axis").get("xyz"),sep=" ")
            self.transform.append((origin,r,axis))

    def xyz(self,q):
        r=np.broadcast_to(np.eye(3),(len(q),3,3))
        p=np.zeros((len(q),3))
        for angle,(origin,r0,axis)in zip(q.T,self.transform):
            p+=r@origin
            r=r@r0@Rotation.from_rotvec(angle[:,None]*axis).as_matrix()
        return p+r@rig.TCP,r

    def extra(self,q,local):
        a=np.empty((len(q),6,3))
        for i,p in enumerate(q):
            self.d.qpos[:]=p
            self.d.qvel[:]=0
            rig.mj.mj_forward(self.model,self.d)
            M=np.empty((6,6))
            rig.mj.mj_fullM(self.model,M,self.d.qM)
            c=M-np.diag(np.diag(M))
            a[i,:,0]=self.d.qfrc_bias
            a[i,:,1]=c@local[i,:,-1]
            a[i,:,2]=c@local[i,:,0]/(.05**2)
        p,_=self.xyz(q[:8])
        for y,z in zip(p,q[:8]):
            np.testing.assert_allclose(y,rig.fk(self.src,z),atol=1.e-10,rtol=0)
        return a


def evaluate(cases,task,kin=None):
    part, group, label, inputs, prev, goal, actual = (np.array(x) for x in zip(*cases))
    names = ("goal","last","axis","stack")+(("gravity","coupled")if kin else ())
    extra=kin.extra(prev,inputs)if kin else None
    target=actual-goal
    out=[]
    for omitted in sorted(set(group[part=="validation"])):
        test=(group==omitted)&(part=="validation")
        train=(group!=omitted)
        if kin:
            train&=part=="train"
        assert not (set(label[train]) & set(label[test]))
        assert set(group[train]).isdisjoint(set(group[test]))
        files=sorted(set(label[test]))
        if kin:
            true_xyz,true_rot=kin.xyz(actual[test])
        for method in names:
            if method=="goal":
                y=goal[test]
            elif method=="last":
                y=prev[test]
            elif method=="stack":
                z=inputs.reshape(len(group),-1)
                y=goal[test]+ridge(z[train],target[train],z[test])
            else:
                z=inputs
                if method in ("gravity","coupled"):
                    z=np.concatenate((inputs,extra[:,:,:1 if method=="gravity" else 3]),axis=2)
                bias=np.stack([ridge(z[train,i],target[train,i],z[test,i]) for i in range(6)],axis=1)
                y=goal[test]+bias
            error=y-actual[test]
            if kin:
                xyz,rot=kin.xyz(y)
                dist=1000*np.linalg.norm(xyz-true_xyz,axis=1)
                angle=1000*Rotation.from_matrix(rot@true_rot.transpose(0,2,1)).magnitude()
            for nm in files:
                j=label[test]==nm
                rm=lambda a:float(np.sqrt(np.mean(a[j]**2)))
                out.append(dict(task=task,condition=omitted,record=nm,method=method,
                                train_files=len(set(label[train])),train_n=int(train.sum()),n=int(j.sum()),
                                joint_rms_mrad=1000*rm(error),joint_worst_mrad=1000*abs(error[j]).max(),
                                tcp_rms_mm=rm(dist) if kin else "NA",
                                tcp_p95_mm=np.percentile(dist[j],95) if kin else "NA",
                                rotation_rms_mrad=rm(angle) if kin else "NA"))
    return out

def run(data,pub,out):
    kin=Kinematics(data)
    totals, counts=[],[]
    for task in ("hold","next","UR5_NIST","early2","early4"):
        pack,stat=nist(pub) if task=="UR5_NIST" else piper(data,task)
        rows=evaluate(pack,task,None if task=="UR5_NIST" else kin)
        totals+=rows
        for part in sorted(set(z[0] for z in stat)):
            for group in sorted(set(z[1] for z in stat if z[0]==part)):
                obs=[z for z in stat if z[0]==part and z[1]==group]
                counts.append(dict(task=task,part=part,condition=group,files=len(obs),
                              proposed=sum(z[2]for z in obs),included=sum(z[3]for z in obs)))
        for method in dict.fromkeys(z["method"]for z in rows):
            x=[r for r in rows if r["method"]==method]
            print(task,method,len(x),sum(q["n"]for q in x),
                  [round(float(np.mean([q[k]for q in x])),6)
                   for k in ("joint_rms_mrad","tcp_rms_mm","rotation_rms_mrad") if x[0][k]!="NA"])
    table(out,"arm_stopping.csv",totals)
    table(out,"arm_stopping_counts.csv",counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("piper_h","public","out"):
        p.add_argument(a,type=Path)
    args=p.parse_args()
    assert __debug__
    run(args.piper_h,args.public,args.out)
