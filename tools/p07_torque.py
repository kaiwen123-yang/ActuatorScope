"""AS-P07N. Supplemental, zero-calibration neural torque observer. No future sensor input."""
import argparse
from hashlib import sha256
import time

from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax

import dense_controls as dc
import matched_axis as m
import p07_net as tr
import p07_score as score
import p07_freeze as panel
from feedback_predict import GAINS as TRAIN_GAINS

DEST = tr.ROOT / "torque"
STAMP = DEST/"frozen.sha256"
MODEL = "na_torque"


def tick(state, command):
    # Same nominal drive as matched_axis.drive, now stepped inside the feedback scan.
    q, v, current, integral = state
    e = command - q
    raw = 25*e - .6*v + integral
    limited = j.clip(raw, -3., 3.)
    integral = integral + .001*(70*e + 15*(limited-raw))
    amp = .5*current + .5*limited/.6
    velocity = v + .001*.3*(current+amp)/m.MASS
    return q + .0005*(v+velocity), velocity, amp, integral


def rollout(net, weights, h, reference, gains, modes, rng=None):
    # Modes 0/1/2 = proportional, PI and difference. The pending command at t=0
    # comes from the history. At t+1 the first held torque correction is computed.
    n, k = len(h), len(gains)
    tile = lambda x: j.broadcast_to(x[:, None], (n,k))
    last = j.moveaxis(h[:, -1], -1, 0)
    q0 = tile(last[1]+last[2]*(last[3]+.001))
    zero = j.zeros_like(q0)
    drive = tick((q0,tile(last[2]),tile(last[5]),zero), tile(last[0]))
    hist = (h/j.asarray(dc.SCALES)).reshape(n,1,8,dc.WIDTH)
    hist = j.broadcast_to(hist,(n,k,8,dc.WIDTH))
    training = rng is not None
    keys = jax.random.split(rng,len(m.START)) if training else j.arange(len(m.START))

    def block(carry, inputs):
        base, dx, dv, history, angle, memory = carry
        target, key = inputs
        e = target[:,None]-angle
        stored = j.where(modes==1,memory+e,e)
        feedback = j.where(modes==1,e+.075*stored,j.where(modes==2,e+.55*(e-memory),e))
        request = target[:,None]+gains*feedback
        q,v,amp,_ = base
        now = j.stack((request,q+dx,v+dv,zero,zero,amp),-1)/j.asarray(dc.SCALES)
        token = j.pad(now, ((0,0),(0,0),(dc.WIDTH-6,0)))

        def apply(prior,current):
            return net.apply(weights,prior.reshape(n,-1),current,ts=.017,training=training,
                             rngs={"dropout":key} if training else None)[0][:,0]
        residual = .65*j.tanh(jax.vmap(apply,in_axes=(1,1),out_axes=1)(history,token))
        offset = j.einsum("tij,bkj->bkti",j.asarray(m.MAP),j.stack((dx,dv,residual),-1))

        def one(state,_):
            new = tick(state,request)
            return new,new[0]
        end,nominal = jax.lax.scan(one,base,None,length=m.PERIOD)
        curve = j.moveaxis(nominal,0,-1)+offset[...,0]
        updated = j.concatenate([history[:,:,1:],token[:,:,None]],2)
        # curve spans q(t+2) through q(t+18). q(t+17) drives the next update.
        return (end,offset[:,:,-1,0],offset[:,:,-1,1],updated,curve[...,-2],stored),(curve,request)

    _,(curves,issued) = jax.lax.scan(block,(drive,zero,zero,hist,q0,zero),(reference[:,::17].T,keys))
    path = curves.transpose(1,2,0,3).reshape(n,k,-1)[...,:199]
    return j.concatenate([drive[0][...,None],path],-1),issued.transpose(1,2,0)


def train(net):
    h,ref,y = tr.data()  # Prior 96 parents, P only. No P07 trajectories.
    gains = j.asarray(TRAIN_GAINS)
    tx = optax.chain(optax.clip_by_global_norm(1.),optax.adamw(
        optax.warmup_cosine_decay_schedule(1e-5,1e-4,20,m.STEPS,5e-6),weight_decay=1e-4))

    def loss(w,h,targets,truth,key):
        pred,_ = rollout(net,w,h,targets,gains,j.zeros(5),key)
        err = 100.*(pred-truth)
        rho = lambda x:j.mean(j.sqrt(1.+x*x)-1.)
        pos = rho(err)+2.*rho(err-err[:,1:2])
        risk = tr.risk(pred,truth,targets)
        return pos+.20*risk,(pos,risk)

    @jax.jit
    def step(w,st,h,r,y,key):
        (val,(pos,risk)),grad = jax.value_and_grad(loss,has_aux=True)(w,h,r,y,key)
        delta,st = tx.update(grad,st,w)
        return optax.apply_updates(w,delta),st,j.stack([val,pos,risk,optax.global_norm(grad)])

    for seed in m.SEEDS:
        dest = DEST/f"{MODEL}_{seed}"
        if dest.with_suffix(".msgpack").exists():
            load(seed)
            continue
        w = dc.init(net,seed)
        num = sum(x.size for x in jax.tree.leaves(w))
        st, rng = tx.init(w), np.random.default_rng(seed)
        indices,log = [],[]
        start = time.monotonic()
        for t in range(m.STEPS):
            ix = rng.integers(len(h),size=m.BATCH)
            # Consume the same calibration-mask RNG draw, but never acquire a probe.
            mask = rng.permutation(m.BATCH)<m.BATCH//2
            indices.append(np.stack((ix,mask),-1))
            cid = ix%len(y)
            key = jax.random.fold_in(jax.random.key(seed+100),t)
            w,st,line = step(w,st,h[ix],ref[cid],y[cid],key)
            log.append(line)
            if t+1 in (1,20,100,200,300,400):
                print(seed,t+1,np.asarray(line),round(time.monotonic()-start,2),flush=True)
                assert np.isfinite(np.asarray(line)).all()
        trace = np.asarray(jax.device_get(log))
        assert trace.shape==(400,4) and np.isfinite(trace).all() and trace[:,-1].max()>0
        blob = serialization.to_bytes(w)
        sample = sha256(np.asarray(indices,"<i8").tobytes()).hexdigest()
        np.savez(dest.with_suffix(".npz"),sha=sha256(blob).hexdigest(),sample=sample,
                 params=num,trace=trace)
        dest.with_suffix(".msgpack").write_bytes(blob)


def load(seed):
    stem = DEST/f"{MODEL}_{seed}"
    blob = stem.with_suffix(".msgpack").read_bytes()
    with np.load(stem.with_suffix(".npz")) as data:
        trace = data["trace"]
        assert sha256(blob).hexdigest()==str(data["sha"])
        assert np.isfinite(trace).all() and trace.shape == (400,4)
        row = dict(model=MODEL, seed=seed, params=int(data["params"]), steps=400, batch=16,
                   sample_sha=str(data["sample"]), weights_sha=str(data["sha"]),
                   last50=float(trace[-50:,0].mean()),pos50=float(trace[-50:,1].mean()),
                   risk50=float(trace[-50:,2].mean()),max_preclip=float(trace[:,-1].max()))
    return blob,row


def write(tag, rows):
    path = score.OUT/f"p07_torque_{tag}.csv"
    if path.exists():
        assert score.csv_rows(path)==[{k:str(v) for k,v in row.items()} for row in rows], path.name
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = score.csv.DictWriter(fh,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_name(seed):
    return DEST / f"{MODEL}_{seed}_forecast.npz"


def freeze(net):
    h, ref = panel.inputs()
    gains = j.asarray(np.tile(score.GAINS, 2), dtype=j.float32)
    modes = j.asarray(np.repeat([1,2], 5))

    @jax.jit
    def forward(w,h,r,k,c):
        return rollout(net,w,h,r,k,c)

    logs = []
    for seed in m.SEEDS:
        blob,row = load(seed)
        w = serialization.from_bytes(dc.init(net,seed),blob)
        q = np.empty((len(h),10,200),"f")
        updates = np.empty((len(h),10,12),"f")
        for i in range(0,len(h),32):
            q[i:i+32],updates[i:i+32] = jax.device_get(forward(w,h[i:i+32],ref[i:i+32],gains,modes))
        q = q.reshape(len(h),2,5,200)
        updates = updates.reshape(len(h),2,5,12)
        assert np.isfinite(q).all() and np.isfinite(updates).all()
        assert np.array_equal(q[:,0,0],q[:,1,0]) and np.all(q[...,0]==q[:,0:1,0:1,0])
        cut = h[:,-1,1]+h[:,-1,2]*(h[:,-1,3]+.001)
        actual = score.issued(q.astype(float),ref.astype(float),cut.astype(float))
        clock = np.max(abs(actual-updates))
        ix = np.arange(0,len(h),32)
        alt = ref[ix].copy()
        alt[:,-1] += .2
        reverse = np.asarray(forward(w,h[ix],alt,gains[::-1],modes[::-1])[0])[:,::-1]
        diff = np.max(abs(q[ix].reshape(len(ix),10,200)-reverse))
        # For k=0, the old feedforward procedure is a separate clock cross-check.
        _, base, stamps = m.drive(h[ix,-9:],ref[ix,None,:])
        prev = np.asarray(dc.rollout(net,w,h[ix],base,stamps))[:,0]
        zero = np.max(abs(q[ix,0,0]-prev))
        print(seed,"command, order, previous zero-gain",clock,diff,zero,flush=True)
        assert max(clock,diff,zero) < 1e-5
        choice = score.rms(q.astype(float)-ref[:,None,None,:].astype(float)).argmin(-1)
        values = dict(qhat=q.reshape(2,1024,2,5,200),choice=choice.reshape(2,1024,2))
        file = run_name(seed)
        if file.exists():
            with np.load(file) as saved:
                for key, value in values.items():
                    np.testing.assert_array_equal(saved[key],value)
        else:
            np.savez(file,**values)
        logs.append(dict(**row,command_peak=clock,order_peak=diff,zero_peak=zero,
                         qhat_sha=score.digest(q,"<f4"),choice_sha=score.digest(choice,"<i8")))
    write("lock", logs)


def preflight():
    h, refs = panel.inputs()
    ref = refs[:1024].astype(float)
    rows = score.csv_rows(score.OUT/"p07_manifest.csv")
    names, idx = score.layout(rows)
    lock = score.csv_rows(score.OUT/"p07_torque_lock.csv")
    assert [int(row["seed"]) for row in lock] == list(m.SEEDS)
    train = score.csv_rows(score.OUT/"p07_training.csv")
    stamp = sha256()
    mainfiles = score.source_files() + [score.TOOLS/"p07_torque.py"]
    for path in sorted(mainfiles) + [score.OUT/p for p in ("p07_torque_lock.csv","p07_manifest.csv",
                                                           "p07_training.csv","p07_predictions.csv")]:
        stamp.update(path.relative_to(score.ROOT).as_posix().encode())
        stamp.update(sha256(path.read_bytes().replace(b"\r\n",b"\n")).digest())
    stamp.update(sha256((tr.ROOT/"confirm_inputs.mat").read_bytes()).digest())
    records = {}
    paths = {(r["model"],int(r["seed"])):r for r in score.csv_rows(score.OUT/"p07_predictions.csv")
             if r["policy"]=="zero" and r["model"] in ("full","wide2","wide6")}
    for row in lock:
        seed = int(row["seed"])
        _, verified = load(seed)
        assert verified["weights_sha"] == row["weights_sha"]
        assert {r["sample_sha"] for r in train if int(r["seed"])==seed} == {verified["sample_sha"]}
        paths[MODEL,seed] = row
    assert len(paths)==8
    for (name,seed),row in paths.items():
        file = run_name(seed) if name == MODEL else tr.ROOT/"pred"/f"zero_{name}_{seed}.npz"
        stamp.update(sha256(file.read_bytes()).digest())
        with np.load(file,allow_pickle=False) as data:
            q, choice = data["qhat"],data["choice"]
        assert score.digest(q,"<f4")==row["qhat_sha"] and score.digest(choice,"<i8")==row["choice_sha"]
        assert q.shape==(2,1024,2,5,200) and choice.shape==(2,1024,2)
        assert np.isfinite(q).all() and np.array_equal(q[:,:,0,0],q[:,:,1,0])
        assert np.all(q[...,0]==q[:,:,0:1,0:1,0])
        costs = score.rms(q.astype(float)-ref[None,:,None,None])
        np.testing.assert_array_equal(costs.argmin(-1),choice)
        records[name,seed] = q,choice
    return stamp.hexdigest(),(rows,idx,ref,records)



def aggregate(idx,ref,records,y):
    draws = np.random.default_rng(70716).integers(64,size=(2000,64))
    weights = np.stack([np.bincount(d,minlength=64) for d in draws])/64.
    fields = ("regret","tracking","fixed","zero_gain","benefit_fixed","benefit_zero","worse_fixed",
              "worse_zero","q_all","centered","pair_gap","cost_mae","q_chosen","miss")
    columns = [score.FIELDS.index(k) for k in fields]
    runs,summary,contrasts = [],[],[]
    for v,view in enumerate(score.VIEWS):
        values = {}
        for (model,seed),(q,choice) in records.items():
            # The torque model has no friction estimate. Exclude the parameter metric entirely.
            z = score.metrics(q[v].astype(float),choice[v],np.zeros((len(y),8)),ref,
                              y,np.zeros(len(y)))[0][...,columns]
            assert np.isfinite(z).all()
            values.setdefault(model,[]).append((seed,z))
        for group, indices in (("novel",idx[:,2:]), ("seen",idx[:,:2]), ("all",idx)):
            ix = indices.reshape(64,-1)
            for u,ctrl in enumerate((*score.CTRL,"equal")):
                tag = dict(view=view,group=group,controller=ctrl,parents=64,histories=ix.size)
                parents = {}
                for model, samples in values.items():
                    samples_by_parent,p95,maximum = [],[],[]
                    for seed, item in samples:
                        block = item[ix].mean(2) if ctrl=="equal" else item[ix,u,:]
                        samples_by_parent.append(block.mean(1))
                        p95.append(np.quantile(block[...,0],.95,method="inverted_cdf"))
                        maximum.append(block[...,0].max())
                        runs.append(dict(**tag,model=model,seed=seed,
                                         **dict(zip(fields,block.mean((0,1)))),
                                         regret_p95=p95[-1],regret_worst=maximum[-1]))
                    means = np.mean(samples_by_parent,0)
                    parents[model] = means
                    summary.append(dict(**tag,model=model,seeds=len(samples),
                                        **dict(zip(fields,means.mean(0))),
                                        regret_p95=np.mean(p95),regret_worst=max(maximum)))
                for model in ("wide2","wide6","full"):
                    diff = parents[MODEL]-parents[model]
                    lo,hi = score.parent_bounds(diff,weights)
                    for k,field in enumerate(fields):
                        contrasts.append(dict(**tag,model=MODEL,reference=model,metric=field,
                                              delta=diff[:,k].mean(),lo=lo[k],hi=hi[k],
                                              negative_parents=int((diff[:,k]<-1e-9).sum())))
    return {"runs":runs,"summary":summary,"comparisons":contrasts}


def evaluate(rows,idx,ref,records):
    y,_ = score.load_truth(rows,ref)
    for tag, table in aggregate(idx,ref,records,y).items():
        write(tag,table)
        print("p07_torque_"+tag,len(table))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for option in ("train","freeze","check-inputs","score"):
        mode.add_argument("--"+option,action="store_true")
    p.add_argument("--expect")
    args = p.parse_args()
    if args.train or args.freeze:
        assert jax.default_backend()=="gpu" and jax.config.jax_default_matmul_precision=="highest"
        net = m.official()
        DEST.mkdir(exist_ok=True,parents=True)
        if args.train:
            train(net)
        else:
            freeze(net)
        return
    if args.score:
        score.require(STAMP.is_file() and STAMP.read_text().strip()==args.expect,"missing preflight")
    value, ctx = preflight()
    print("P07N panel",value,flush=True)
    if args.check_inputs:
        STAMP.write_text(value+"\n")
    else:
        score.require(args.expect==value,"supplemental lock changed")
        evaluate(*ctx)


if __name__ == "__main__":
    main()
