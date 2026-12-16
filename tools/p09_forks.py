"""AS-P09. Development-only plant interventions. No learned forecasts or hardware.
Verify with python -B tools/p09_forks.py. Add --write to create the CSV.
"""
import argparse
import csv
import io
import numpy as np
from p09_saturation import prepare, plant, require, digest, OUT

DEST = OUT / "p09_forks.csv"


def rms(x):
    return 1000*np.sqrt(np.mean(x**2, axis=0))


def summarize(name, changed, truth, ref, mask, strong, span, rank):
    # Each response has dimensions time x history x plan. Tracking uses the
    # published interval-start reference and the corresponding interval-end q.
    delta = changed - truth
    j = rms(truth-ref[:, :, None])
    j_new = rms(changed-ref[:, :, None])
    chosen = j_new.argmin(1)
    cost = j[np.arange(len(j)), chosen]-j.min(1)
    d = rms(delta[:, :, 1:] - delta[:, :, :1]).mean(1)
    move = rms(delta[:, :, 0])
    flips = chosen != j.argmin(1)
    return dict(experiment=name, strong=strong, rank=rank, points=span,
                parents=int(mask.sum()/4), histories=int(mask.sum()),
                base_shift_mrad=move[mask].mean(), action_shift_mrad=d[mask].mean(),
                action_p95_mrad=np.percentile(d[mask],95), flips=int(flips[mask].sum()),
                regret_mrad=cost[mask].mean(), max_regret_mrad=cost[mask].max())


def main(write):
    rows, same, strong, cmd, ref, ratio, hz, limit = prepare('repeat',881221)
    require(np.array_equal(same, ~strong[:128]), "match")
    groups = [(~strong,0), (strong,1)]
    out = []
    q, raw, _, cut = plant(cmd, ratio, hz, limit)
    require(all(digest(q[:, i]) == r['q_sha256'] for i,r in enumerate(rows)), "truth")
    q = q.astype(float)
    for mode,idx in [('outer',8), ('inner',9), ('friction',5)]:
        alt, pre, _, x = plant(cmd, ratio, hz, limit, reset=mode)
        require(np.array_equal(pre[:600],raw[:600]), "history")
        expected = cut.copy()
        expected[idx] = 0
        require(np.array_equal(x,expected), "wrong reset")
        for mask, s in groups:
            for n in [20,50,200]:
                out.append(summarize(mode, alt[:n].astype(float), q[:n], ref[:n], mask,s,n,1))

        # Oracle substitutions are offline sensitivity checks only.
        for what,z in [('keep_base', q[:,:,:1]+(alt.astype(float)-alt[:,:,:1])),
                       ('keep_effect', alt[:,:,:1]+(q-q[:,:,:1]))]:
            for mask,s in groups:
                out.append(summarize(mode+'_'+what,z,q,ref,mask,s,200,1))

    # Three time shifts x three amplitudes x two signs plus the shared reference.
    # Nonoverlapping pulses on the existing 17 ms clock. The perturbation is
    # constructed at double precision and then cast like the reference generator.
    amp = .02+.02*np.random.RandomState(881221).rand(384)[320:]
    amp = np.tile(np.repeat(amp,2),2)
    new = np.repeat(cmd[:, :, :1], 19, axis=2)
    new[:, :, :7] = cmd
    for k in (1,2):
        b = 600+51*k
        envelope = np.repeat([.5,1.,.5],17)
        new[b:b+51,:,1+6*k:7+6*k] += (envelope[:,None,None]*amp[None,:,None]*
                                          np.array([1,-1,3,-3,5,-5]))
    # New suffixes use the published float32 base plus the scaled pulse.
    new = new.astype(np.float32).astype(float)
    response, _, _, x = plant(new,ratio,hz,limit)
    require(np.array_equal(response[:,:,:7],q) and np.array_equal(x,cut), "base replay")
    for k in range(3):
        require((response[:51*k+1,:,1+6*k:7+6*k] == response[:51*k+1,:,:1]).all(), "prefix")
    response = response.astype(float)
    # For each family, across the three menus, use every nonzero branch once.
    for family in ('same_time','mixed_time'):
        used = []
        for offset in range(3):
            ids = [0]
            for a in range(3):
                k = (offset + (a if family == 'mixed_time' else 0)) % 3
                ids.extend([1+6*k+2*a, 2+6*k+2*a])
            used.extend(ids[1:])
            wave = (new[600:,:,ids[1:]]-new[600:,:,:1])/amp[None,:,None]
            sv = np.linalg.svd(wave.transpose(1,0,2),compute_uv=False)
            ranks = (sv > sv[:,:1]*1.e-5).sum(1)
            rank = 1 if family=='same_time' else 3
            require((ranks==rank).all(), "numerical rank")
            require(np.allclose((wave**2).sum((0,2)),1785,rtol=2e-6), "pulse budget")
            panel = response[:,:,ids]
            cost = rms(panel-ref[:,:,None]).reshape(2,128,7)
            # Regret of the best common choice, given access to both cost
            # vectors but forced to choose one index. A bound only for equal inputs.
            common = cost.mean(0).min(1)-cost.min(2).mean(0)
            diff = panel[:,:,1:] - panel[:,:,:1]
            separation = rms(diff[:,:128]-diff[:,128:]).mean(1)
            for mask,s in groups:
                ix = mask[:128]
                out.append(dict(experiment=family,strong=s,rank=rank,points=200,parents=32,
                                histories=128,offset=offset,pairs=64,
                                pair_switches=int((cost[0].argmin(1)!=cost[1].argmin(1))[ix].sum()),
                                paired_effect_gap_mrad=separation[ix].mean(),
                                common_choice_cost_mrad=common[ix].mean(),
                                max_common_choice_mrad=common[ix].max(),
                                base_to_best_mrad=(cost[:,:,0]-cost.min(2))[:,ix].mean()))
        require(sorted(used)==list(range(1,19)), "menu allocation")
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in out for k in r)),lineterminator='\n')
    w.writeheader()
    for row in out:
        w.writerow({k:format(v,'.9g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    if write:
        DEST.write_bytes(buf.getvalue().encode())
    require(DEST.read_text(encoding='utf-8')==buf.getvalue(), "fork table mismatch")
    print(buf.getvalue())


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    main(cli.parse_args().write)
