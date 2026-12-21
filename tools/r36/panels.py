"""Stage 0. Development records only. Source arrays stay in controlled storage."""
from common import *
import csv,sys,math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from public11.records import pace

def export(tag,rows):
    check(rows and all(len(r[0])>0 for r in rows),tag)
    x,u,y=[np.concatenate([r[i] for r in rows]) for i in range(3)]
    check(all(np.isfinite(z).all() for z in [x,u,y]),"nonfinite")
    rec=np.repeat(np.arange(len(rows)),[len(r[0]) for r in rows])
    save(DATA/(tag+".npz"),x=x,u=u,y=y,rec=rec)
    return dict(traces=len(rows),steps=len(x),axes=x.shape[1],target_mrad=float(np.mean(abs(y[...,0]))*1000),
                hold_mrad=float(np.mean(abs(y[...,0]+u[...,0]))*1000),hold_current_A=float(np.mean(abs(y[...,1]))))

def hpanel():
    d=DATA/"h/dev108"
    check(sha(d/"SHA256SUMS")=="a470742b3e67e587d5ee6bbf9c51a4bc34c742e296ba96b84747a61ae49b5198","H list")
    index={s.split()[1]:s.split()[0] for s in (d/"SHA256SUMS").read_text().splitlines()}
    check(len(set(index.values()))==108,"H input collisions")
    meta=DATA/"h/metrics.tsv"
    check(sha(meta)=="83ba641493fb2fffc31f2fdc9440bf7c92d3dfdcf5dcfd180b5e3a1e807fcf4a","H metadata")
    with meta.open() as fp:
        table={r["id"]:r for r in csv.DictReader(fp,delimiter="\t")}
    out={};sources=set()
    for part,n in zip(["train","validation"],[96,12]):
        rows=[];gaps=[];ages=[];families=[];valid=total=0;spans=[]
        for f in sorted((d/part).glob("*/command.npz")):
            check(index[f.relative_to(d).as_posix()]==sha(f),"H corrupt")
            r=table[f.parent.name];check(r["split"]==part,"cross-fold")
            with np.load(f,allow_pickle=False) as a:
                t=a['t_ns'];cmd=a["submitted_ns"];v=a["valid"]
                u=a["goal_rad"];q=a["q_rad"];i=a["current_A_sdk"]
                check(not a["force_valid"].any(),"check force provenance")
                check((a["source_ns"][v]<=t[v,None]).all() and (cmd[v]<=t[v]).all(),"H clock")
                check(np.allclose(a["current_i16"]*.001,i),"H current scale")
                check(v.sum()==int(r['matched']),"H count")
                digest=hashlib.sha256(u.tobytes()+a['goal_width_m'].tobytes()).hexdigest()
                check(digest not in sources,"duplicate command stream")
                sources.add(digest)
                rows.append(windows(t*1e-9,q,i,u,v,a["segment"],.075,cmd*1e-9,.05))
                valid+=int(v.sum());total+=len(v)
                ages.extend((t[v,None]-a["source_ns"][v,:6]).ravel()*1e-6)
                gaps.extend(np.diff(cmd)*1e-6);families.append(r['family'])
                spans.append(int(np.sum(np.ptp(u,axis=0)>.2*np.pi/180)))
        check(len(rows)==n and len(Counter(families))==12,"H split")
        out[part]=dict(**export("H_"+part,rows),valid=valid,intervals=total,cmd_ms=stats(gaps),
              first_six_channel_age_ms=stats(ages),moving_axes_histogram=np.bincount(spans,minlength=7).tolist())
        save(DATA/("families_"+part+".npz"),family=np.unique(families,return_inverse=True)[1])
    report("H",splits=out,unique_goal_streams=len(sources),force_observations=0)

def kpanel():
    d=SRC/"p28/ak"
    m=json.loads((TOP/"results/p29_ak.json").read_text())
    for name,h in m["inputs"].items():
        check(sha(d/"P22"/name if name.endswith(".csv") else d/name/"raw.log")==h,"K receipt")
    f=d/"band/events.csv";check(sha(f)==m["derived"]["band"],"K band")
    with f.open() as fp:events=list(csv.DictReader(fp))
    out={};rows=[]
    for kind in ("chirp","multisine"):
        reps=[];gaps=[];lat=[]
        for r in range(1,4):
            m=[a for a in events if a["kind"]==kind and int(a["repetition"])==r]
            cmd=[a for a in m if a["phase"]=="target_request"]
            rx=[a for a in m if a["phase"]=="response"]
            check([a["index"] for a in rx]==[a["index"] for a in cmd],"K pair")
            get=lambda rec,k:np.array([float(a[k]) for a in rec])
            t=get(rx,"mono_ns")*1e-9;ts=get(cmd,"mono_ns")*1e-9
            q=np.deg2rad(get(rx,"raw_deg"));i=get(rx,"iq_A");u=np.deg2rad(get(cmd,"target_deg"))
            check((t>ts).all(),"K causality")
            rows.append(windows(t,q[:,None],i[:,None],u[:,None],np.ones(len(q),bool),np.zeros(len(q)),.030,ts,.020))
            reps.append(np.stack([q,i,u],1))
            gaps.extend(np.diff(t)*1000);lat.extend((t-ts)*1000)
        z=np.stack(reps)
        differences=np.stack([z[p]-z[r] for p,r in ((0,1),(1,2),(0,2))])
        out[kind]=dict(repeats=3,points=len(z[0]),arrival_ms=stats(gaps),request_to_rx_ms=stats(lat),
            index_aligned_rms_q_mrad_i_A_u_mrad=(np.sqrt(np.mean(differences**2,axis=(0,1)))*[1000,1,1000]).tolist(),same_trajectory=bool(np.all(z[:,:,2]==z[:1,:,2])))
    report("K",waves=out,source=export("K",rows),devices=1)

def ppanel():
    # Only the verified single-drive PACE subset. Reserve four independent load groups for training
    # and a fifth group for an additional-source diagnostic. No release/test aliases.
    files=SRC/"p26/public";index=files/"SHA256SUMS"
    check(sha(index)=="03aaa307714d0519789d986817a8ea0eb3d9ceb33e9803d3c2e65c71ec0f5afb","P index")
    records=[r.split(maxsplit=1) for r in index.read_text().splitlines()]
    check(len(records)==622,"P inventory")
    selected=[r for r in records if r[1].startswith("P11/") and r[1].split('/')[1] in ("pace_slice.zip","sts.zip","xl330.zip","kr300")]
    with ThreadPoolExecutor(6) as pool:
        check(all(pool.map(lambda r:sha(files/r[1])==r[0],selected)),"P subset receipt")
    rows=[];group=[];cadence=[]
    for r in pace(files/"P11"):
        t=r.t.ravel()
        # Future commands not presumed known: take current issued u_n with target q_{n+stride}.
        dt=float(np.median(np.diff(t)));stride=max(1,round(.02/dt))
        ix=np.arange(0,len(t),stride)
        q,i,u=r.q[ix],r.aux[ix,1:2],r.u[ix]
        clock=t[ix]
        z=windows(clock[1:],q[1:],i[1:],u[:-1],np.ones(len(ix)-1,bool),np.zeros(len(ix)-1),
                  .03,clock[:-1],.02)
        rows.append(z);group.append(r.group);cadence.append(dt*1e3)
    check(len(rows)==15 and len(set(group))==5,"PACE groups")
    hold=sorted(set(group))[-1]
    out={name:export(name,[w for g,w in zip(group,rows) if (g==hold)==flag]) for name,flag in [('P',False),('PX',True)]}
    report("P",archive_index_entries=len(records),verified_files=len(selected),input_dt_ms=stats(cadence),groups=5,sets=out)

if __name__=="__main__":
    verify()
    {"H":hpanel,"K":kpanel,"P":ppanel}[sys.argv[1]]()
