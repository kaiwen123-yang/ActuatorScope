"""Read-only DX status and artifact verification. Public mode uses the Python standard library.
The D57-only freeze action creates an index from the closed manifests, never starts any jobs.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

SRC=Path(__file__).resolve().parent
TOP=SRC.parents[1]
REPORT=TOP/"experiments/r39"
INDEX=REPORT/"dx_public_index.csv"
STAGES=REPORT/"dx_stages.csv"
TOTALS=REPORT/"dx_totals.json"
REPLACEMENTS={"dxguard":"dxguard2","dxshapefit":"dxshapeaudit","dxbalscore":"dxbalfix",
              "dxwavescore":"dxwavecheck","dxhcontrol":"dxhfixed","dxsurfcpu":"dxsurfacecpu","dxissueclock":"dxissuegrade"}
ORIGINS={"dxguard":0,"dxshapefit":12,"dxbalscore":15,"dxwavescore":18,"dxhcontrol":48,"dxsurfcpu":0,"dxissueclock":19}

def digest(file):
    with file.open("rb")as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def require(ok,item):
    if not ok:raise ValueError(str(item))

def load(file):
    def reject(token):raise ValueError((file.name,token))
    return json.loads(file.read_text(encoding="utf8"),parse_constant=reject)

def tabular(rows):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=tuple(rows[0]),lineterminator="\n")
    w.writeheader();w.writerows(rows)
    return buf.getvalue()

def table(file):
    with file.open(encoding="utf8",newline="")as f:return list(csv.DictReader(f))

def data_files():
    return [p for p in sorted(REPORT.glob("dx_*"))if p.suffix in (".csv",".json",".svg")
            and p not in (INDEX,STAGES,TOTALS)]

def programs():
    keep={".py",".sh",".cpp",".inc",".h",".cu"}
    collection={p for p in SRC.iterdir()if p.name.startswith(("dx_","mx_dx"))and p.suffix in keep}
    return sorted(collection|{SRC/"mx_flow.py",SRC/"mx_tmux.sh"})

def validate_files(files):
    csv_rows=0
    for p in files:
        if p.suffix==".py":ast.parse(p.read_text(encoding="utf8"),filename=p.name)
        elif p.suffix==".json":load(p)
        elif p.suffix==".svg":
            tree=ElementTree.parse(p)
            for node in tree.iter():require(not node.tag.endswith(("script","foreignObject")),p)
        elif p.suffix==".csv":
            with p.open(encoding="utf8",newline="")as f:
                records=csv.reader(f);header=next(records)
                require(len(header)==len(set(header)),(p.name,"duplicate header"))
                for i,row in enumerate(records):
                    require(len(row)==len(header),(p.name,i,len(row)))
                    for val in row:
                        require(val.strip().lower()not in ("nan","-nan","inf","+inf","-inf","infinity","-infinity"),(p.name,i,val))
                    csv_rows+=1
    return csv_rows

def validate_links():
    n=0
    for p in sorted(REPORT.glob("dx_*.md")):
        message=p.read_text(encoding="utf8")
        for value in re.findall(r"\]\(([^)\s]+)\)",message):
            if value.startswith(("https://","http://","#")):continue
            dest=(p.parent/unquote(value.split("#")[0])).resolve()
            require(dest.is_relative_to(TOP)and dest.exists(),(p.name,value));n+=1
    return n

def sessions():
    import shutil
    if not shutil.which("tmux"):return None
    q=subprocess.run(["tmux","list-sessions","-F","#{session_name}"],capture_output=True,text=True)
    if q.returncode and "no server"in q.stderr:return []
    if q.returncode:return None
    return sorted(t for t in q.stdout.splitlines()if t.startswith(("as39-mx-dx","as39-dxjoin-dx","as39-dxlink-dx")))

def status(root):
    tracked={p.parent for p in root.glob("dx*/manifest.json")}
    finished=0;failed=0;open_jobs=[]
    for d in sorted(tracked):
        if not (d/"state.json").exists():
            open_jobs.append((d.name,"waiting for state"))
            continue
        v=load(d/"state.json");rc=list(root.glob(d.name+".wrapper.??????.exit"))
        if len(rc)==1 and rc[0].stat().st_size:
            code=int(rc[0].read_text())
            if v["state"]=="complete"and code==0:finished+=1;continue
            if v["state"]=="failed"and code==1 and d.name in REPLACEMENTS:failed+=1;continue
        open_jobs.append((d.name,v["state"],v.get("done"),v.get("total"),v.get("failed")))
    print(json.dumps(dict(registered=len(tracked),complete=finished,failed_historical=failed,open_or_unresolved=open_jobs,tmux=sessions())))
    return open_jobs

def collect(root,verify_bytes=True,pending=False):
    from mx_flow import verify
    stages=[];mapping=defaultdict(list);known_files={}
    for fp in sorted(root.glob("dx*/manifest.json")):
        base=fp.parent;tag=base.name
        require(re.fullmatch("dx[a-z0-9_]+",tag),tag)
        state=load(base/"state.json")
        wrappers=list(root.glob(tag+".wrapper.??????.exit"))
        if pending and (state["state"]=="active" or not wrappers):continue
        require(len(wrappers)==1,(tag,"wrapper count"))
        manifest=load(fp)
        rc=int(wrappers[0].read_text())
        failed=tag in REPLACEMENTS
        if failed:
            require(rc==1 and state["state"]=="failed"and state["done"]==ORIGINS[tag],(tag,"unrecognized historical failure"))
            require(load(root/REPLACEMENTS[tag]/"state.json")["state"]=="complete",tag)
        else:require(state["state"]=="complete"and rc==0,(tag,state["state"],rc))
        ledger=manifest["spec"];issues=[];deps=set();source=[]
        for name,sha in manifest["inputs"].items():
            p=Path(name)
            if p not in known_files:known_files[p]=digest(p)
            if known_files[p]!=sha:issues.append(p.name)
            if p.is_relative_to(root):
                group=p.relative_to(root).parts[0]
                if re.fullmatch("dx[a-z0-9_]+",group)and group!=tag:deps.add(group)
            if p.is_relative_to(TOP):source.append([p.relative_to(TOP).as_posix(),sha])
        allow=["dx_realtime.py"]if tag=="dxguard"else []
        require(issues==allow,(tag,issues))
        require(len(ledger)==state["total"],tag)
        jobs=outputs=size=0;times=[];ends=[];entries=[]
        for task,definition in ledger.items():
            path=base/task;stamp=path/"done.json"
            if not stamp.exists():
                require(failed and task in state["failed"]+state["blocked"],(tag,task))
                continue
            sig=load(stamp)
            verify(path,verify_bytes)
            require(sig["deps"]=={a:digest(base/a/"done.json")for a in definition["deps"]},(tag,task,"upstream"))
            require(Path(sig["command"][2]).name==definition["script"],(tag,task,"entry"))
            require(list(map(str,definition["args"]))==sig["command"][3:],(tag,task,"args"))
            require(sig["exit"]==0,(tag,task,"exit"))
            jobs+=1;times.append(sig["started"]);ends.append(sig["ended"])
            for key,(n,h)in sig["files"].items():
                outputs+=1;size+=n
                entries.append([task,key,n,h])
                if not failed and key.endswith((".csv",".json")):
                    mapping[h].append(f"{tag}/{task}/{key}")
        require(jobs==state["done"],tag)
        require(jobs+len(state["failed"])+len(state["blocked"])==len(ledger),tag)
        stamp=lambda a:hashlib.sha256(json.dumps(sorted(a),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
        stages.append(dict(stage=tag,state=state["state"],wrapper=rc,planned=len(ledger),signed=jobs,
             failed=len(state["failed"]),blocked=len(state["blocked"]),outputs=outputs,bytes=size,
             first=min(times,default=""),last=max(ends,default=""),replacement=REPLACEMENTS.get(tag,""),
             previous_source=" ".join(issues),input_stages=" ".join(sorted(deps)),
             code_sha256=stamp(source),files_sha256=stamp(entries)))
    stages.sort(key=lambda r:(r["first"]or "9999",r["stage"]))
    return stages,mapping

def rollup(stages):
    valid=[q for q in stages if q["state"]=="complete"]
    old=[q for q in stages if q["state"]=="failed"]
    return dict(registered=len(stages),completed=len(valid),failures={q["stage"]:q["replacement"]for q in old},
           signed_completed=sum(int(q["signed"])for q in valid),
           outputs_completed=sum(int(q["outputs"])for q in valid),logical_bytes_completed=sum(int(q["bytes"])for q in valid),
           signed_on_failed=sum(int(q["signed"])for q in old),
           failed_tasks=sum(int(q["failed"])for q in old),blocked_tasks=sum(int(q["blocked"])for q in old))

def catalog(mapping):
    rows=[]
    for file in data_files()+programs():
        key=digest(file)
        if file.parent==SRC:kind="program";origin=""
        elif file.suffix==".svg":kind="figure";origin="tools/r39/dx_figure.py"
        else:
            kind="aggregate";items=mapping.get(key,[])
            require(items,("unknown provenance",file.name))
            origin="|".join(sorted(items))
        rows.append(dict(file=file.relative_to(TOP).as_posix(),kind=kind,origin=origin,
                     bytes=file.stat().st_size,sha256=key))
    return rows

def access(private,write,preview):
    from mx_flow import DIR
    open_jobs=status(DIR)
    if not preview:require(not open_jobs,"some stages are unfinished")
    stages,mapping=collect(DIR,verify_bytes=private,pending=preview)
    rows=catalog(mapping)
    totals=rollup(stages)
    outcomes=dict(**totals,aggregate_files=sum(r["kind"]=="aggregate"for r in rows),
                  figures=sum(r["kind"]=="figure"for r in rows),
                  programs=sum(r["kind"]=="program"for r in rows),index_rows=len(rows))
    print(json.dumps(outcomes))
    if preview:return
    require(totals["failures"]==REPLACEMENTS,"unexpected graph inventory")
    files={STAGES:tabular(stages),INDEX:tabular(rows),TOTALS:json.dumps(outcomes,indent=2,sort_keys=True)+"\n"}
    if write:
        require(sessions()==[],"a DX session is still active or cannot be listed")
        require(private and not any(p.exists()for p in files),"full verification and an empty catalog required")
        for f,v in files.items():f.write_bytes(v.encode())
    else:
        for f,v in files.items():require(f.read_bytes()==v.encode(),f)

def check_last_trials():
    # The module dx_crosscheck covers the earlier fixed groups. These are the last two public studies.
    from dx_crosscheck import counts
    clock=table(REPORT/"dx_bank_clock_counts.csv")
    sign=load(REPORT/"dx_bank_clock_result.json")
    require(len(clock)==len(sign["methods"])==8,"clock arms")
    require([v["method"]for v in clock]==sign["methods"],"clock order")
    slots={r["method"]:r for r in clock}
    for i,r in enumerate(clock):
        n=int(r["n"]);total=int(r["packets"])
        require(n==sign["n"]and total==64*n and 0<=n-int(r["complete"])<=int(r["late"])<=total,r)
        require(int(r["applied"])+int(r["discarded"])==int(r["any_edit"]),r)
        require(0<=int(r["applied"])<=int(r["accepted"])<=int(r["available"])<=n,r)
        require(0<=int(r["correct"])<=n and int(r["false_alarm"])<=n-int(r["correct"]),r)
    compare=table(REPORT/"dx_bank_clock_results.csv")
    require(len(compare)==8*2*5,"comparison count")
    pairs=set()
    for r in compare:
        counts(r)
        k=r["method"];ref=r["reference"];policy=slots[k]
        pairs.add((k,ref,r["timeline"]))
        require(r["n"]==policy["n"],r)
        if r["timeline"]=="timed":
            both=min(int(policy["complete"]),int(slots[ref]["complete"]))
            require(0<=int(r["above01"])<=int(r["accepted_joint"])<=int(r["accepted_task"])<=both,r)
            if k in sign["methods"][3:]:require(int(r["accepted_task"])<=int(policy["applied"]),r)
        else:require(r["timeline"]=="unpaced"and not r["accepted_joint"]and not r["accepted_task"],r)
    require(len(pairs)==len(compare),"repeated clock row")
    require(len(table(REPORT/"dx_bank_clock_pairs.csv"))==sign["tests"],"clock contrasts")
    mn=load(REPORT/"dx_multinoise_result.json")
    data=table(REPORT/"dx_multinoise_transfer.csv")
    require([r["method"]for r in data]==mn["policies"],"design order")
    require(len(table(REPORT/"dx_multinoise_pairs.csv"))==mn["tests"],"noise contrasts")
    for r in data:
        n=int(r["n"]);total=int(r["conditions"])
        a,b,c,d=(int(r[k])for k in ("admitted","joint","repeated","above01"))
        require(n==mn["n"]and total==n*2 and 0<=a<=int(r["proposed"])<=n,r)
        require(0<=d<=b<=int(r["task"])<=2*a,r)
        require(2*c<=b and int(r["repeated_above01"])<=c and 2*int(r["repeated_above01"])<=d,r)
        require(0<=int(r["over5"])<=int(r["lost"])<=2*a-b,r)
    return dict(clock_comparisons=len(compare),timed_packets=sum(int(r["packets"])for r in clock),
            missed_packets=sum(int(r["late"])for r in clock),noise_policies=len(data))

def public():
    totals=load(TOTALS);stages=table(STAGES);index=table(INDEX)
    require(len(set(t["stage"]for t in stages))==len(stages),"stage repetition")
    for k,v in rollup(stages).items():require(totals[k]==v,k)
    require(totals["failures"]==REPLACEMENTS,"historical status")
    retained_groups={r["stage"]:r for r in stages}
    for r in stages:
        valid=r["state"]=="complete"
        require(r["state"]in ("complete","failed")and int(r["wrapper"])==int(not valid),r["stage"])
        require(int(r["planned"])==sum(int(r[f])for f in ("signed","failed","blocked")),r["stage"])
        require(all(re.fullmatch("[0-9a-f]{64}",r[k])for k in ("code_sha256","files_sha256")),r["stage"])
        if valid:require(r["planned"]==r["signed"]and not r["replacement"],r["stage"])
        else:require(retained_groups[r["replacement"]]["state"]=="complete",r["stage"])
    files=data_files()+programs()
    require(len(index)==len(files)==totals["index_rows"],"coverage")
    require(totals["aggregate_files"]==sum(t["kind"]=="aggregate"for t in index),"aggregate count")
    for kind,key in (("program","programs"),("figure","figures")):
        require(sum(t["kind"]==kind for t in index)==totals[key],kind)
    completed={q["stage"]for q in stages if q["state"]=="complete"}
    for r,p in zip(index,files):
        require(TOP/r["file"]==p and p.stat().st_size==int(r["bytes"])and digest(p)==r["sha256"],r["file"])
        if r["kind"]=="aggregate":
            require(p.parent==REPORT and p.suffix in (".csv",".json"),r["file"])
            require(all(item.split("/")[0]in completed for item in r["origin"].split("|")),r["file"])
        elif r["kind"]=="figure":
            require(p.suffix==".svg"and r["origin"]=="tools/r39/dx_figure.py" and (TOP/r["origin"]).exists(),r["file"])
        else:require(p.parent==SRC and r["kind"]=="program"and not r["origin"],r["file"])
    csv_rows=validate_files(files+[STAGES,INDEX,TOTALS])
    print(json.dumps(dict(**totals,csv_rows=csv_rows,local_links=validate_links(),**check_last_trials())))

def main():
    ap=argparse.ArgumentParser()
    options=ap.add_mutually_exclusive_group()
    for key in ("preview","private","status","freeze"):options.add_argument("--"+key,action="store_true")
    args=ap.parse_args()
    if args.status:
        from mx_flow import DIR
        status(DIR)
    elif args.preview:
        print("public structural check",validate_files(data_files()+programs()),validate_links())
        access(False,False,True)
    elif args.private or args.freeze:
        access(True,args.freeze,False);public()
    else:public()
if __name__=="__main__":main()
