"""P13Q locked action rules. Exposure indicators are constructed only for scoring."""
import numpy as np

from tools.risk12.core import pick, require
from .model import BASELINES, CONFIG, VARIANTS


def policies(p, quantiles):
    """Yield (name, action, ungated proposal, acceptance or None, all-action U or None)."""
    for name in BASELINES:
        yield name, p[name], p[name], None, None
    for name in VARIANTS:
        point = p[name+"_point"]
        upper = point+quantiles[name]*p[name+"_scale"]
        preferred = point.argmin(1)
        robust = upper.argmin(1)
        cap = np.where(p["gain"] <= CONFIG["gain_cap"], point, np.inf).argmin(1)
        yield name+"_point", preferred, preferred, None, upper
        yield name+"_cap", cap, cap, None, upper
        yield name+"_upper", robust, robust, None, upper
        for tag, proposed in (("point", preferred), ("upper", robust)):
            approved = pick(upper, proposed) <= CONFIG["margin"]
            for fallback in ("GN4", "cap060"):
                rule = f"{name}_{tag}_gate_{fallback}"
                yield rule, np.where(approved, proposed, p[fallback]), proposed, approved, upper


def masks(p, actual):
    """Truth-dependent subgroups for evaluation only, inaccessible to the selector."""
    n = len(actual)
    regret = actual-actual.min(1, keepdims=True)
    hits = np.take_along_axis(regret, p["world_choice"], axis=1) <= CONFIG["common_tolerance"]
    g0 = p["G0"]
    agree = g0 == p["cost8"]
    return dict(all=np.ones(n, bool), G0_cost8_same=agree,
                G0_cost8_both_wrong=agree & (pick(regret, g0) > CONFIG["common_tolerance"]),
                G0_cost8_both_over5=agree & (pick(regret, g0) > CONFIG["margin"]),
                unanimous8=(p["world_choice"][:, :8] == g0[:, None]).all(1),
                unanimous21=(p["world_choice"] == g0[:, None]).all(1),
                no_best8=~hits[:, :8].any(1), no_best21=~hits.any(1),
                missing8_recovered_D9=(~hits[:, :8].any(1)) & hits[:, 12:].any(1),
                high_G0=pick(p["gain"], g0) > CONFIG["gain_cap"])


def verify_policy(p, y, quantiles):
    n = len(y)
    require(y.shape == (n, 7) and n % 8 == 0 and p["world_choice"].shape == (n, 21),
            "inconsistent population")
    require(np.array_equal(p["G0"], p["world_choice"][:, 0]), "G0 mismatch")
    require(all(np.isfinite(v).all() for v in p.values()) and np.isfinite(y).all(), "bad data")
    for selector, choice, original, accepted, upper in policies(p, quantiles):
        require(np.isin(choice, np.arange(7)).all(), "action outside menu")
        if accepted is not None:
            require(np.array_equal(choice[accepted], original[accepted]), "acceptance mismatch")
            require((pick(upper, choice)[accepted] <= CONFIG["margin"]).all(), "threshold bypass")
        if upper is not None:
            require(upper.shape == y.shape and (upper >= 0).all(), "regret bound")
    require(len(list(policies(p, quantiles))) == 28, "missing policy")
