"""Verify the first-date CALPAK model inputs and export aggregate training receipts only."""
import csv
import contact_fit38 as f
from core38 import sha,read,write,DOC
from closed38 import export


def main():
    f.setup()
    assert read(f.ROOT/"contact_fit_checked.json")["unique_inputs"]==17
    inputs={}
    for k in ("files.csv","timing.csv","changes.csv","checked.json","clock.json"):
     src=f.ROOT/("contact_fit_"+k)
     inputs[src.name]=sha(src)
     (DOC/src.name).write_bytes(src.read_bytes())
    heads={}
    for n in f.MODES:
     params,nets=f.networks(n)
     heads[n]=dict(scale=float(params["scale"]),summary=sha(f.C/(n+"_fit.json")),weights=len(nets))
     assert len(nets)==9
    for kind in ("rows","trace","weights"):
     total=[]
     for mode in f.MODES:
      q=f.C/(mode+"_"+kind+".csv")
      total.extend(csv.DictReader(q.open()))
     path=DOC/("contact_training_"+kind+".csv")
     export(path,total)
     inputs[path.name]=sha(path)
     print(kind,len(total),flush=True)
    write(DOC/"contact_training.json",dict(archive=sha(f.ROOT/"source.json"),files=inputs,program=f.source(),
                                         summaries=heads,training=len(f.TRAIN),steps=18*1200))
    print(heads)


if __name__=="__main__":
    main()
