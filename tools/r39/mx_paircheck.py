"""Aggregate corrected MX11 evidence, without treating repeated windows as new systems."""
from mx_flow import DIR,write,verify_graph,verify
from base39 import export
import csv,json
import numpy as np
from pathlib import Path
import sys
from scipy.stats import t

def prepare_graphs(out):
    roots={};table={};hist=[]
    for graph in ("inverse","longid"):
        verify_graph(graph,True)
        root=DIR/graph
        tasks=json.loads((root/"manifest.json").read_text())["spec"]
        meta=lambda k:json.loads((root/k/"done.json").read_text())
        pre=[k for k in tasks if k.startswith(("fit_","lock"))]
        post=[k for k in tasks if k.startswith("score_")]
        lock=max(meta(k)["ended"]for k in pre);started=min(meta(k)["started"]for k in post)
        assert lock<=started and all(set(pre)<=set(meta(k)["deps"])for k in post)
        for job in post:
            file="outcomes.csv" if graph=="inverse" else "observed.csv"
            if graph=="inverse":
                leaf=verify(root/("h"+job.split("_")[-1]))
                with np.load(leaf/"history.npz")as tape:
                    np.testing.assert_array_equal(tape["full3"],tape["iter3"])
                    hist+=tape["length"].tolist()
            with (verify(root/job)/file).open()as f:
                for a in csv.DictReader(f):
                    old=graph=="inverse"
                    key=a["method"]
                    if key=="full3":continue
                    i=int(a["parent"]),int(a["phase"]),int(a["side"])
                    assert i not in table.setdefault(key,{})
                    bad=float(a["charge"])>1.e-7 or float(a["fine_charge" if old else "finebad"])>1.e-7
                    gain=float(a["gain"]);h=float(a["fine_gain" if old else "fine"])
                    table[key][i]=[gain,float(bad),float(min(h,gain)>1e-7 and not bad),gain*(not bad)]
        roots[graph]=dict(last_plan=lock,first_truth=started,summary=json.loads((verify(root/"summary")/"result.json").read_text()))
    rows=[]
    with (verify(DIR/"longid/summary")/"recovered.csv").open()as f:results=list(csv.DictReader(f))
    arr={}
    for r in results:
        k=r["method"]
        assert len(table[k])==512
        v=np.array([table[k][i]for i in sorted(table[k])])
        np.testing.assert_allclose(v.mean(0),[float(r["mean_gain"]),int(r["bad"])/512,
                    int(r["both"])/512,float(r["qualified_gain"])],atol=1.e-12,rtol=0)
        arr[k]=v.reshape(128,4,4).mean(1)
    for method,other in (("response","direct"),("response","iter3"),("response1","iter3"),
       ("full3_corrected","iter3"),("warm","full3_corrected"),("two_density","full3_corrected"),
       ("diverse","full3_corrected"),("diverse","two_density"),("iter3","prior")):
        x=arr[method]-arr[other]
        for j,metric in enumerate(("gain_mm","any_charge","qualified_win","qualified_mm")):
            se=np.std(x[:,j],ddof=1)/np.sqrt(len(x))
            rows.append(dict(method=method,other=other,metric=metric,difference=x[:,j].mean(),se=se))
    for r in rows:
        band=r["se"]*t.ppf(1-.025/len(rows),127)
        r.update(low=r["difference"]-band,high=r["difference"]+band)
    out.mkdir(exist_ok=False)
    export(out/"mx_recovered.csv",results)
    export(out/"mx_recovered_pairs.csv",rows)
    write(out/"mx_recovered.json",dict(runs=roots,ten_duplicate=len(hist),lengths=sorted(set(hist))))
    print("Corrected totals, paired comparisons",len(arr),len(rows))
if __name__=="__main__":prepare_graphs(Path(sys.argv[1]))
