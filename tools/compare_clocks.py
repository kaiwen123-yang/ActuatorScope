"""AS-010W. Pair both label clocks by identity on the same new simulation parents."""
import csv
import numpy as np
from score_matched import OUT, BOOT_SEED, VIEWS, MODELS, ENDPOINTS, csv_rows, require


def get_rows(name):
    rows = csv_rows(name+"_score_parents.csv")
    result = {(r["domain"], r["view"], r["model"], r["parent_id"]):
              np.asarray([float(r[f]) for f in ENDPOINTS]) for r in rows}
    require(len(result) == len(rows) == 1536, name)
    return result


def main():
    newer, previous = get_rows("transfer"), get_rows("previous")
    require(newer.keys() == previous.keys(), "different parents")
    by_domain = {d: sorted({k[-1] for k in newer if k[0] == d}) for d in ("id","ood")}
    require(len(set(by_domain["id"] + by_domain["ood"])) == 96, "overlap")
    draws = {d:np.random.default_rng(BOOT_SEED+i).integers(48, size=(2000,48))
             for i, d in enumerate(by_domain)}
    rows = []
    for domain in ("all","id","ood"):
        domains = list(by_domain) if domain == "all" else [domain]
        for v in VIEWS:
            for m in MODELS:
                groups = []
                for d in domains:
                    keys = [(d,v,m,p) for p in by_domain[d]]
                    groups.append(np.array([[newer[k],previous[k]] for k in keys]))
                counts = np.concatenate(groups)
                diff = counts[:,0]-counts[:,1]
                if m == "driver":
                    require(np.all(diff == 0), "shared drive changed")
                sampled = np.concatenate([g[draws[d],0]-g[draws[d],1]
                                          for d,g in zip(domains, groups)], axis=1).mean(1)
                lo,hi = np.quantile(sampled,[.025,.975],axis=0)
                for j,metric in enumerate(ENDPOINTS):
                    rows.append(dict(domain=domain, view=v, model=m, metric=metric,
                                     parents=len(counts), prior=counts[:,1,j].mean(),
                                     refit=counts[:,0,j].mean(), delta=diff[:,j].mean(),
                                     lo=lo[j], hi=hi[j], improved=(diff[:,j] < -1e-9).sum(),
                                     tied=(abs(diff[:,j])<=1e-9).sum(), worse=(diff[:,j]>1e-9).sum()))
    with (OUT / "transfer_clocks.csv").open("w", newline="", encoding="utf8") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "paired contrasts, held training labels minus original labels")


if __name__ == "__main__":
    main()
