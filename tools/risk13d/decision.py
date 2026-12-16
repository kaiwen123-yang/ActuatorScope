"""P13QD frozen rules. One new choice at most from the same seven preplanned alternatives."""
import numpy as np

from tools.risk12.core import pick, require
from .rank import CFG


def novel(score, votes, reference):
    """If the original bank already spans seven choices, preserve GN4."""
    no_vote = votes == 0
    best = np.where(no_vote, score, np.inf).argmin(1)
    return np.where(no_vote.any(1), best, reference)


def suggestions(d):
    vote, reference = d["vote"], d["gn"]
    require(vote.shape == (len(reference), 7) and np.all(vote.sum(1) == 21), "vote count")
    out = {m:d[m].argmin(1) for m in ("kernel", "direct", "prior", "fused")}
    for m in ("kernel", "direct", "prior", "fused"):
        out[m+"_novel"] = novel(d[m], vote, reference)
    return out


def confidence(d, candidate):
    ref = pick(d["fused"], d["gn"])
    alt = pick(d["fused"], candidate)
    return (ref-alt)/(.25+ref+alt)


CHOICES = ("direct_novel", "kernel_novel", "prior_novel", "fused_novel", "direct", "fused")


def harm_statistic(d, candidate, cost):
    harmful = pick(cost, candidate) > pick(cost, d["gn"])+CFG["tol"]
    rank = np.where(harmful, np.maximum(confidence(d, candidate), 0.), 0.)
    return rank.reshape(-1, 8).max(1)


def calibrate(d, cost):
    require(cost.shape == (128*8, 7), "calibration population")
    index = int(np.ceil(129*(1-CFG["alpha"])))
    require(index == CFG["rank"], "changed quantile")
    proposed = suggestions(d)
    return {m:float(np.sort(harm_statistic(d, proposed[m], cost))[index-1]) for m in CHOICES}


def actions(d, cutoffs):
    """Default primary: direct_novel_rank. Strict inequality reverts ties to GN4."""
    reference = d["gn"]
    for method, chosen in (("G0", d["first"]), ("cost8", d["cost8"]), ("GN4", reference)):
        yield method, chosen, chosen, None
    v = suggestions(d)
    for key, candidate in v.items():
        yield key, candidate, candidate, None
    for key in CHOICES:
        candidate = v[key]
        score = confidence(d, candidate)
        for suffix, threshold in (("rank", 0.), ("harm", cutoffs[key])):
            selected = np.where(score > threshold, candidate, reference)
            yield key+"_"+suffix, selected, candidate, cutoffs[key] if suffix == "harm" else None
