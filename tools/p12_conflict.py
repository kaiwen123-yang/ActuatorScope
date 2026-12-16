"""On-demand short-history lower bound and paired gate decomposition. Offline only."""
import numpy as np
from p12_screen import fetch,ci
from p12_gate import table


def study():
    rows = []
    for version in ("original","excited"):
        dev = fetch("dev",version)
        d = fetch("repeat",version)
        for t in range(4):
            train = dev["parent"]%4==t
            tol = np.quantile(abs(dev["aa"][train]),.95)
            fixed = dev["J"][train].mean(0).argmin()
            ix = d["parent"]%4==t
            cost = d["J"][ix]
            r = cost-cost.min(1,keepdims=True)
            n = len(r)//8
            draws = np.random.default_rng(111217).integers(n,size=(10000,n))
            cost_pair = r.reshape(-1,2,7)
            forced = cost_pair.mean(1).min(1)
            for lag in (0,16,24):
                take = lambda s:d[f"{s}_{lag}"][ix,0].astype(int)
                def reg(model):
                    chosen = take(model)
                    return r[np.arange(len(r)),chosen].reshape(-1,2).mean(1)
                model = reg("GN4")
                for q,rule in enumerate(("strict","tolerance")):
                    matched = d[f"match_{lag}"][ix[::2],q]
                    sets = cost_pair<=(0. if q==0 else tol)
                    conflict = matched & ~(sets[:,0]&sets[:,1]).any(1)
                    segments = {"conflict":conflict,"shared":matched&~conflict,
                                "unmatched":~matched,"all":np.ones_like(matched)}
                    for key,keep in segments.items():
                        ctr = keep.reshape(n,4).sum(1)
                        def mean(v):
                            return v[keep].mean() if keep.any() else "NA"
                        def contribution(v):
                            a = (keep*v).reshape(n,4).mean(1)
                            lo,hi = ci(a[draws].mean(1))
                            return a.mean(),lo,hi
                        gain,lo,hi = contribution(reg("G1")-model)
                        # A short-history method with identical inputs must
                        # select one common index for each strictly paired case.
                        bound = contribution(forced-model)
                        fixed_loss = cost_pair[:,:,fixed].mean(1)
                        fixed_gain = contribution(fixed_loss-model)
                        g0 = contribution(reg("G0")-model)
                        separated = np.diff(take("GN4").reshape(-1,2),axis=1)[:,0]!=0
                        rows.append(dict(program=version,task=t+1,lag_ms=lag,rule=rule,group=key,
                           pairs=int(keep.sum()),parents=(ctr>0).sum(),all_parents=n,
                           common_oracle_regret=mean(forced),G1_regret=mean(reg("G1")),
                           G0_regret=mean(reg("G0")),GN4_regret=mean(model),
                           GN4_different=int((keep&separated).sum()),fixed_index=fixed,
                           fixed_regret=mean(fixed_loss),G1_minus_GN4_share=gain,lo=lo,hi=hi,
                           common_minus_GN4_share=bound[0],common_lo=bound[1],common_hi=bound[2],
                           fixed_minus_GN4_share=fixed_gain[0],fixed_lo=fixed_gain[1],fixed_hi=fixed_gain[2],
                           G0_minus_GN4_share=g0[0],G0_lo=g0[1],G0_hi=g0[2]))
                    assert abs(sum(x["G1_minus_GN4_share"] for x in rows[-4:-1])-rows[-1]["G1_minus_GN4_share"])<1e-9
    table("conflict",rows)
    print(len(rows),"rows, verified additive splits")


if __name__=="__main__":
    study()
