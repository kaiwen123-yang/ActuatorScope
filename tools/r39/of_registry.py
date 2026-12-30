"""Verify OF aggregates and frozen receipts. Public mode needs the standard library only."""
from dx_registry import (require,load,table,tabular,validate_files,rollup,digest,TOP,SRC,REPORT)
from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict
import re,sys,json,hashlib
INDEX=REPORT/"of_public_index.csv"
STAGES=REPORT/"of_stages.csv"
TOTALS=REPORT/"of_totals.json"
REPLACED={"ofworld":"ofbranch"}
PARTIAL={"ofworld":0}
RECIPES=set("""ofcases ofdata offit ofrisk ofgrade ofworld ofbranch oftrain ofcompare ofjudge ofmenu ofpick ofcontrol ofsummary ofwitness ofrouter ofroute ofrep ofhold ofclock ofquarter ofspeed oftransfer ofadapt ofswap ofhit""".split())
def public_files():
    return sorted(p for p in REPORT.glob("of_*")if p.suffix in (".json",".csv",".svg")
                  and p not in (INDEX,STAGES,TOTALS))+sorted([p for p in SRC.glob("*of*.py")
                    if p.name.startswith("of_") or p.stem[3:]in RECIPES and p.name.startswith("mx_")]+[SRC/"mx_flow.py",SRC/"mx_tmux.sh",SRC/"dx_after.py",SRC/"dx_registry.py",SRC/"jx_figure.py",SRC/"nr_terms.cpp"])

def stamp(a):
    return hashlib.sha256(json.dumps(sorted(a),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
def record(root,preview):
    from mx_flow import verify
    matching=defaultdict(list);stages=[];stored={}
    for p in sorted(root.glob("of*/manifest.json")):
        home=p.parent;tag=home.name
        if tag not in RECIPES:continue
        state=load(home/"state.json")
        if preview and state["state"]=="active":continue
        done=state["state"]=="complete"
        issue=tag in REPLACED
        require(done or issue and state["state"]=="failed",tag)
        require(done!=issue and not state["running"]and not state["waiting"],tag)
        exits=list(root.glob(tag+".wrapper.??????.exit"))
        codes=sorted(int(e.read_text())for e in exits)
        require(codes==[int(issue)],(tag,codes))
        if issue:
            require(len(state["failed"])==84 and state["blocked"]==["summary"],tag)
            for node in state["failed"]:
                msg=(home/node/"run001/log").read_text()
                require("operands could not be broadcast" in msg and "(12,) (1,13)" in msg,node)
            require(load(root/REPLACED[tag]/"state.json")["state"]=="complete",tag)
        require(len(list(root.glob(tag+".wrapper.??????")))==len(codes),tag)
        data=load(p);sources=[];deps=set();entries=[];jobs=0;times=[];ends=[]
        for path,sha in data["inputs"].items():
            file=Path(path)
            if file not in stored:stored[file]=digest(file)
            require(stored[file]==sha,(tag,file.name))
            if file.is_relative_to(TOP):sources.append([file.relative_to(TOP).as_posix(),sha])
            if file.is_relative_to(root):
                name=file.relative_to(root).parts[0]
                if name!=tag and re.fullmatch("(?:dx|jx|kv|lh|nr|of)[a-z0-9_]+",name):deps.add(name)
        for action,task in data["spec"].items():
            folder=home/action
            if not (folder/"done.json").exists():
                require(issue and action in state["failed"]+state["blocked"],(tag,action));continue
            sig=load(folder/"done.json");verify(folder)
            require(sig["deps"]=={k:digest(home/k/"done.json")for k in task["deps"]},(tag,action,"inputs"))
            require(Path(sig["command"][2]).name==task["script"]and sig["command"][3:]==list(map(str,task["args"])),(tag,action))
            times.append(sig["started"]);ends.append(sig["ended"]);jobs+=1
            for key,(n,sha)in sig["files"].items():
                entries.append([action,key,n,sha])
                if done and key.endswith((".csv",".json")):matching[sha].append(f"{tag}/{action}/{key}")
        require(len(data["spec"])==state["total"]==jobs+len(state["failed"])+len(state["blocked"]),tag)
        require(jobs==state["done"]and (done or jobs==PARTIAL[tag]),tag)
        stages.append(dict(stage=tag,state=state["state"],wrapper=int(issue),cli_rejected=len(codes)-1,planned=state["total"],
            signed=jobs,failed=len(state["failed"]),blocked=len(state["blocked"]),replacement=REPLACED.get(tag,""),
            outputs=len(entries),bytes=sum(v[2]for v in entries),first=min(times,default=""),last=max(ends,default=""),
            input_stages=" ".join(sorted(deps)),code_sha256=stamp(sources),files_sha256=stamp(entries)))
    idx=[]
    for p in public_files():
        sha=digest(p);kind="program"if p.parent==SRC else"figure"if p.suffix==".svg"else"aggregate"
        src=""if kind=="program"else"tools/r39/of_figure.py"if kind=="figure"else"|".join(sorted(matching[sha]))
        require(src or kind=="program",p.name)
        idx.append(dict(file=p.relative_to(TOP).as_posix(),kind=kind,origin=src,bytes=p.stat().st_size,sha256=sha))
    return stages,idx

def count(stages,idx):
    return dict(**rollup(stages),cli_rejected=sum(int(r["cli_rejected"])for r in stages),index_rows=len(idx),
       **{k:sum(r["kind"]==k for r in idx)for k in ("program","aggregate","figure")})
def private(mode):
    from mx_flow import DIR
    stages,idx=record(DIR,mode=="--preview");s=count(stages,idx)
    print(json.dumps(s))
    if mode=="--preview":return
    require(s["failures"]==REPLACED and s["completed"]==25,"incomplete inventory")
    data={INDEX:tabular(idx),STAGES:tabular(stages),TOTALS:json.dumps(s,sort_keys=True,indent=2)+"\n"}
    if mode=="--freeze":
        require(not any(p.exists()for p in data),"catalog exists")
        for p,t in data.items():p.write_bytes(t.encode())
    else:
        for p,t in data.items():require(p.read_bytes()==t.encode(),p.name)

def checks():
    def read(name):return load(REPORT/("of_"+name+".json"))
    def csv(name):return table(REPORT/("of_"+name+".csv"))
    count=0
    for stage,n in (("fit",18),("train",15),("router",15)):
        d=read(stage+"_result")
        fits=next(d[k]for k in ("runs","rows","models")if k in d)
        require(len(fits)==n and all(row.get("updates",row.get("steps"))==1480 for row in fits),stage)
    for name in ("grade","judge","rep"):
        for row in csv(name+"_rates"):
            a,b,c,d=("positive","other","missed","alarms")if name=="grade"else("up","other","miss","alarm")
            if name=="grade":a,b="positives","others"
            require(abs(float(row["pooled_miss"])-int(row[c])/int(row[a]))<1.e-10,row)
            require(abs(float(row["pooled_alarm"])-int(row[d])/int(row[b]))<1.e-10,row)
            if "miss_big"in row:require(int(row["miss_big"])<=int(row["big"]),row)
    for name in ("risk","compare"):
        if name=="risk":
            for row in csv("risk_cuts"):
                if row["method"]not in ("lh","parts","blend","physics"):require(int(row["alarms"])<=int(row["reference"]),row)
        else:require(all(len(v)==24 for v in read("compare_result")["cuts"].values()),name)
    for group in read("data_result")["roots"].values():
        require(group["n"]==72 and max(group["gap"])<1.e-10,group);count+=group["calls"]
    for group in read("branch_result")["sets"].values():
        require(group["gap"]==0.,group);count+=group["executed"]
    for group in read("hold_result").values():
        require(group["gap"]==0. and group["n"]==72,group);count+=group["trials"]
    require(max(read("cases_result")["gap"])<1.e-10,"case identity")
    require(len(csv("summary_witness"))==read("summary_result")["witnesses"],"witness")
    for row in csv("summary_control"):
        require(0<=int(row["large"])<=int(row["joint"])<=int(row["task"])<=int(row["n"])==72,row)
    for row in csv("summary_coverage"):
        require(int(row["drive"])+int(row["missed"])==int(row["per_seed"]),row)
        require(int(row["one_slot"])<=int(row["per_seed"])<=int(row["per_trial"])<=72,row)
    for group in read("control_result")["roots"].values():
        require(group["parents"]==72 and group["parity"]<1.e-7 and max(group["gap"])<1.e-9,group)
    for row in csv("quarter_rates"):require(int(row["large"])<=int(row["joint"])<=int(row["task"])<=int(row["n"]),row)
    require(max(read("quarter_result")["gap"])<1.e-9,"replay")
    for row in csv("clock_clock"):require(int(row["runs"])*64==int(row["ticks"]),row)
    for name in ("clock","speed"):require(read(name+"_result")["max_gap"]<1.e-7,name)
    require(len(csv("speed_pairs"))==48 and len(csv("clock_systems"))==48,"timed")
    for row in csv("transfer_rates"):
        require(int(row["miss_big"])<=int(row["big"]),row)
        require(abs(int(row["miss"])/int(row["up"])-float(row["pooled_miss"]))<1.e-10,row)
        require(abs(int(row["alarm"])/int(row["other"])-float(row["pooled_alarm"]))<1.e-10,row)
    fits=read("adapt_result")["fits"]
    require(len(fits)==18 and all(q["steps"]==640 and q["n"]==48 for q in fits),"adapt models")
    transfer={(r["root"],r["model"]):r for r in csv("transfer_rates")if r["subset"]=="menu"}
    for row in csv("swap_rates"):
        if row["method"]=="drive":
            d=transfer[(row["root"],"drive")]
            require(all(row[k]==d[k]for k in ("up","other","miss","alarm","big","miss_big")),row)
    prior={(r["root"],r["method"]):r for r in csv("summary_control")}
    for row in csv("swap_control"):
        if row["method"]=="drive":
            d=prior[(row["root"],"drive")]
            require(all(row[k]==d[k]for k in ("joint","large","task","over5")),row)
    require(len(csv("swap_contracts"))==read("swap_result")["comparisons"],"contrasts")
    selected=csv("hit_selected")
    require(len(selected)==read("hit_result")["complete"],"selected count")
    for r in csv("swap_control"):
        z=[s for s in selected if s["root"]==r["root"] and s["method"]==r["method"]]
        require(int(r["joint"])==len(z)and int(r["large"])==sum(float(s["worst"])>.01 for s in z),r)
    for r in csv("hit_futures"):
        require(int(r["large"])<=int(r["joint"])<=int(r["task"])<=int(r["draws"])==32,r)
    return count
def public():
    stages=table(STAGES);idx=table(INDEX);totals=load(TOTALS);files=public_files()
    require(count(stages,idx)==totals and totals["failures"]==REPLACED,"rollup")
    complete={r["stage"]for r in stages if r["state"]=="complete"}
    require(complete==RECIPES-set(REPLACED) and len(files)==len(idx),"coverage")
    for r in stages:
        require(int(r["planned"])==sum(int(r[k])for k in ("signed","failed","blocked")),r["stage"])
        require((r["stage"]in complete and r["wrapper"]=="0")or(r["replacement"]in complete and r["wrapper"]=="1"),r["stage"])
    for p,r in zip(files,idx):
        require(TOP/r["file"]==p and digest(p)==r["sha256"]and int(r["bytes"])==p.stat().st_size,p.name)
        if r["kind"]=="aggregate":require(all(h.split("/")[0]in complete for h in r["origin"].split("|")),p.name)
        if r["kind"]=="figure":require(TOP/r["origin"]==SRC/"of_figure.py" and (TOP/r["origin"]).is_file(),p.name)
    rows=validate_files(files+[INDEX,TOTALS,STAGES]);links=0
    for doc in REPORT.glob("of_*.md"):
        for value in re.findall(r"\]\(([^)\s]+)\)",doc.read_text(encoding="utf8")):
            if value.startswith(("http:","https:","#")):continue
            dst=(doc.parent/unquote(value.split("#")[0])).resolve()
            require(dst.is_relative_to(TOP)and dst.exists(),(doc.name,value));links+=1
    print(json.dumps(dict(**totals,csv_rows=rows,local_links=links,paired_B_executions=checks())))
if __name__=="__main__":
    if len(sys.argv)>1:
        require(sys.argv[1:]in (["--private"],["--freeze"],["--preview"]),"mode")
        private(sys.argv[1])
        if sys.argv[1]=="--preview":sys.exit()
    public()
