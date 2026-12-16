"""Development audit of the opened P07 nominal/novel table. Standard library only.

A fixed gain is optimized retrospectively over this whole slice. Not an online
selector or a new evaluation. Gains are shared across PI/PD only in 'shared'.
The oracle can choose a gain per history AND controller even in that row.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "results"
SHA = {
    "p07_score": "1c2945c996e73017a5d27167348533abea2fe797c51115757bc50bdbc8886ff1",
    "p07_score_comparisons": "92a2a07071e7239a680d014ce890682b5dd6e7d3c3db5e36163defec552efa70",
    "p07_score_gains": "3a723234f1e6a8cddbf3190fd31f9585ae1c71c1302c884eb2a3594e978998cd",
}
GAINS = (0., .2, .4, .6, .85)


def read(name):
    data = (OUT / (name + ".csv")).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != SHA[name]:
        raise ValueError(f"source changed: {name}")
    return [r for r in csv.DictReader(io.StringIO(data.decode()))
            if r["view"] == "nominal" and r["group"] == "novel"]


def close(a, b):
    if not abs(float(a) - float(b)) < 1.e-8:
        raise ValueError(f"inconsistent P07 numbers: {a} vs {b}")


def audit():
    scores = {(r["controller"], r["policy"], r["model"]): r for r in read("p07_score")}
    pairs = {(r["controller"], r["policy"]): r for r in read("p07_score_comparisons")
             if r["model"] == "full" and r["reference"] == "wide2"
             and r["policy"] == r["ref_policy"] and r["metric"] == "regret"}
    panel = {}
    for r in read("p07_score_gains"):
        # True tracking results repeat across predictors, seeds and probes.
        c, gain = r["controller"], float(r["gain"])
        vals = float(r["tracking"]), int(r["oracle_count"])
        if panel.setdefault((c, gain), vals) != vals:
            raise ValueError("true costs changed across prediction rows")
        close(r["histories"], 512)
        close(vals[0] - float(r["regret"]), scores[c, "zero", "wide2"]["oracle"])
    for c in ("PI", "PD"):
        close(sum(panel[c, g][1] for g in GAINS), 512)

    for mode in ("PI", "PD", "shared", "per_controller"):
        ctrl = (mode,) if mode in ("PI", "PD") else ("PI", "PD")
        scope = mode if len(ctrl) == 1 else "equal"
        common = min(GAINS, key=lambda g: mean(panel[c, g][0] for c in ctrl))
        chosen = {c: min(GAINS, key=lambda g: panel[c, g][0]) if mode == "per_controller"
                  else common for c in ctrl}
        fixed = mean(panel[c, chosen[c]][0] for c in ctrl)
        oracle = float(scores[scope, "zero", "wide2"]["oracle"])
        headroom = fixed - oracle
        # Marginal optima under P07's first-argmin tie convention. No joint
        # count of optimal gain pairs can be inferred from marginal counts.
        counts = [sum(panel[c, g][1] for c in ctrl) for g in GAINS]
        observations = 512 * len(ctrl)
        for policy in ("zero", "value"):
            a, b = [scores[scope, policy, m] for m in ("full", "wide2")]
            pair = pairs[scope, policy]
            for r in (a, b):
                close(r["parents"], 64)
                close(r["histories"], 512)
                close(r["oracle"], oracle)
                close(r["fixed"], mean(panel[c, .85][0] for c in ctrl))
                close(float(r["tracking"]) - oracle, r["regret"])
            full, wide = float(a["regret"]), float(b["regret"])
            delta = float(pair["delta"])  # full minus wide2, negative favors full
            close(pair["parents"], 64)
            close(delta, full - wide)
            yield dict(fixed_scope=mode, probe=policy, parents=64, histories=512,
                       decisions=observations, PI=chosen.get("PI", ""), PD=chosen.get("PD", ""),
                       oracle_mrad=oracle, fixed_mrad=fixed, headroom_mrad=headroom,
                       zero_gain_mrad=float(b["zero_gain"]),
                       wide2_regret=wide, full_regret=full, delta_mrad=delta,
                       paired_lo=float(pair["lo"]), paired_hi=float(pair["hi"]),
                       wide2_captured_pct=100*(1-wide/headroom),
                       full_captured_pct=100*(1-full/headroom),
                       saved_pct_headroom=-100*delta/headroom,
                       saved_pct_wide2_regret=-100*delta/wide,
                       saved_pct_wide2_tracking=-100*delta/float(b["tracking"]),
                       mode_gain=GAINS[counts.index(max(counts))],
                       mode_count=max(counts), mode_pct=100*max(counts)/observations,
                       A1_marginal="fail" if 2*max(counts) > observations else "pass",
                       A2_max_MDD_mrad=headroom/10, A2_MDD="NA",
                       A3_min_G1_minus_G0_mrad=.20*headroom, A3_structure="NA",
                       A4_matched_pairs="NA")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(audit())
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".10g") if isinstance(v, float) else v
                         for k, v in row.items()})
    target = OUT / "p11_headroom.csv"
    if args.write:
        target.write_bytes(stream.getvalue().encode())
    if target.read_text(encoding="utf-8") != stream.getvalue():
        raise ValueError("P11 headroom report mismatch")
    print(f"PASS: {len(rows)} descriptive rows, 64 reused parents. A1 fails, A2-A4 unmeasured.")


if __name__ == "__main__":
    main()
