"""AS-P13QF. The action menu is the only difference between D and F."""
import numpy as np

from tools.risk12.core import pick, require

MENUS = dict(D=np.arange(0, 49, 8), F=np.arange(49))
RULES = ("joint", "chosen", "harm", "absolute")
FLOOR = .05
BOUND = 5.
EPS = 1.e-8
RANK = 117


def forecasts(base, signed, weight, ref):
    """Tile signed deltas in float32, then compute each world RMS in float64."""
    n = len(ref)
    require(base.shape == (n, 4, 49, 200) and signed.shape == (n, 4, 49, 20)
            and ref.shape == (n, 200) and weight.shape == (n, 4), "view shape")
    require(base.dtype == signed.dtype == weight.dtype == ref.dtype == np.float32, "float32 cache")
    require(np.isfinite(weight).all() and (weight >= 0).all(), "weight")
    np.testing.assert_allclose(weight.sum(1), 1., atol=2.e-7, rtol=0)
    np.testing.assert_array_equal(signed[:, :, 0], 0.)
    def bill(q):
        return np.sqrt(np.mean(np.square(q.astype(float)-ref[:, None, None]), axis=-1))
    raw = bill(base)
    adjusted = bill(base+np.repeat(signed, 10, axis=-1))
    w = weight.astype(float)
    gn = np.sum(raw*w[:, :, None], axis=1)
    corr = np.sum(adjusted*w[:, :, None], axis=1)
    require(np.isfinite(gn).all() and np.isfinite(corr).all(), "forecasts")
    return gn, corr, adjusted, w


def sigma(d, w):
    weights = w/w.sum(1, keepdims=True)
    mu = np.sum(d*weights[:, :, None], axis=1)
    return FLOOR+np.sqrt(np.sum((d-mu[:, None])**2*weights[:, :, None], axis=1))


def pair(average, world, weights, ref_action):
    model = np.take_along_axis(world, ref_action[:, None, None], axis=2)
    return pick(average, ref_action)[:, None]-average, sigma(model-world, weights)


def choose(gn, corr, adjusted, weights):
    result = {}
    ref7 = MENUS["D"][gn[:, MENUS["D"]].argmin(1)]
    for menu, idx in MENUS.items():
        a = gn[:, idx].argmin(1)
        b = corr[:, idx].argmin(1)
        mean = corr[:, idx]
        w = adjusted[:, :, idx]
        d, scale = pair(mean, w, weights, a)
        fixed_gain, fixed_scale = pair(corr, adjusted, weights, ref7)
        abs_scale = sigma(w-w.min(2, keepdims=True), weights)
        result[menu] = dict(g=idx[a], new=idx[b], signed_risk=mean-mean.min(1, keepdims=True),
                            gain=d, scale=scale, scale_abs=abs_scale,
                            fixed=fixed_gain[:, idx], fixed_scale=fixed_scale[:, idx])
    return result


def reduce_costs(candidates, truth_cost):
    """Truth only enters after selecting both strategies, to form audit statistics."""
    n = len(truth_cost)
    require(n%8 == 0 and truth_cost.shape == (n, 49), "complete parents")
    result = {}
    ref7 = candidates["D"]["g"]
    fixed_ref = pick(truth_cost, ref7)
    for menu, idx in MENUS.items():
        p = candidates[menu]
        actual = truth_cost[:, idx]
        gj = pick(truth_cost, p["g"])
        sj = pick(truth_cost, p["new"])
        chosen = np.searchsorted(idx, p["new"])
        d = pick(p["gain"], chosen)
        scale = pick(p["scale"], chosen)
        discrepancy = (p["gain"]-(gj[:, None]-actual))/p["scale"]
        reg = actual-actual.min(1, keepdims=True)
        absolute = (reg-p["signed_risk"])/p["scale_abs"]
        fixed = (p["fixed"]-(fixed_ref[:, None]-actual))/p["fixed_scale"]
        result[menu] = dict(g=p["g"], new=p["new"], gn=gj, signed=sj, oracle=actual.min(1),
                            d=d, scale=scale, scale_abs=pick(p["scale_abs"], chosen),
                            joint=np.maximum(0., discrepancy.max(1)),
                            chosen=np.maximum(0., pick(discrepancy, chosen)),
                            harm=np.where(sj-gj > EPS, np.maximum(0., d/scale), 0.),
                            absolute=np.maximum(0., absolute.max(1)),
                            fixed=np.maximum(0., fixed.max(1)),
                            unique=np.array([len(np.unique(x)) for x in actual]))
    require((result["F"]["fixed"]+1e-12 >= result["D"]["fixed"]).all(), "menu inclusion")
    return result


def threshold(cal):
    result = {}
    for menu in MENUS:
        result[menu] = {}
        for rule in (*RULES, "fixed"):
            x = cal[menu][rule]
            require(x.shape == (1024,) and np.isfinite(x).all(), "calibration count")
            result[menu][rule] = float(np.sort(x.reshape(128, 8).max(1))[RANK-1])
    return result


def policies(summary, q):
    """Each row receives no private labels, costs or audit-only error statistics."""
    for menu in MENUS:
        p = summary[menu]
        g, new = p["g"], p["new"]
        yield menu, "GN4", "NA", g, None
        yield menu, "signed", "NA", new, None
        for source in ((menu,) if menu == "D" else ("F", "D")):
            for rule in RULES:
                cut = q[source][rule]
                if rule == "absolute":
                    upper = cut*p["scale_abs"]
                    select = upper <= BOUND
                else:
                    upper = cut*p["scale"]-p["d"]
                    select = p["d"]/p["scale"] > cut
                yield menu, rule, source, np.where(select, new, g), upper
