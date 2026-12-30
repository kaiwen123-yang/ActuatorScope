"""Verify NR aggregates and frozen receipts. Public mode needs the standard library only."""
from dx_registry import (require,load,table,tabular,validate_files,rollup,digest,TOP,SRC,REPORT)
from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict
import re,sys,json,hashlib
INDEX=REPORT/"nr_public_index.csv"
STAGES=REPORT/"nr_stages.csv"
TOTALS=REPORT/"nr_totals.json"
REPLACED={"nrjoint":"nrresult","nrrevisit":"nrvisit"}
PARTIAL={"nrjoint":2,"nrrevisit":0}
def public_files():
    return sorted(p for p in REPORT.glob("nr_*")if p.suffix in (".json",".csv",".svg")
                  and p not in (INDEX,STAGES,TOTALS))+sorted([p for p in SRC.glob("*nr*.py")
                    if p.name.startswith(("nr_","mx_nr"))]+[SRC/"mx_flow.py",SRC/"mx_tmux.sh",SRC/"dx_after.py",SRC/"dx_registry.py",SRC/"jx_figure.py",SRC/"nr_terms.cpp"])

def stamp(a):
    return hashlib.sha256(json.dumps(sorted(a),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
def record(root,preview):
    from mx_flow import verify
    matching=defaultdict(list);stages=[];stored={}
    for p in sorted(root.glob("nr*/manifest.json")):
        home=p.parent;tag=home.name
        require(re.fullmatch("nr[a-z0-9_]+",tag),tag)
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
            require(sorted(state["failed"])==(["d0","d1"]if tag=="nrrevisit"else["summary"]),(tag,state["failed"]))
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
                if name!=tag and re.fullmatch("(?:dx|jx|kv|lh|nr)[a-z0-9_]+",name):deps.add(name)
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
        src=""if kind=="program"else"tools/r39/nr_figure.py"if kind=="figure"else"|".join(sorted(matching[sha]))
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
    require(s["failures"]==REPLACED and s["completed"]==23,"incomplete inventory")
    data={INDEX:tabular(idx),STAGES:tabular(stages),TOTALS:json.dumps(s,sort_keys=True,indent=2)+"\n"}
    if mode=="--freeze":
        require(not any(p.exists()for p in data),"catalog exists")
        for p,t in data.items():p.write_bytes(t.encode())
    else:
        for p,t in data.items():require(p.read_bytes()==t.encode(),p.name)

def checks():
    def read(name):return load(REPORT/("nr_"+name+".json"))
    def csv(name):return table(REPORT/("nr_"+name+".csv"))
    for k in ("clock","fast","shared","second"):
        q=read(k+"_result")
        require(q["n"]==72 and q["packets"]==64*q["n"]and q["max_gap"]<1.e-7,k)
        require(0<=q["applied"]<=q["accepted"]<=72 and q["on_time"]<=72 and sum(q["choices"])==72,k)
        times={r["section"]:r for r in csv(k+"_times")}
        require(int(times["elapsed"]["over50"])==q["late"],k)
        for r in csv(k+"_results"):
            require(0<=int(r["large"])<=int(r["timely_joint"])<=int(r["joint"])<=int(r["task"])<=int(r["kinematic"])<=int(r["force"])<=72,r)
            require(int(r["joint"])+int(r["burden"])<=72,r)
    for k in ("grade","trade","confirm","result"):
        q=read(k+"_result");pairs=csv(k+"_pairs")
        require(len(pairs)==q["tests"],k)
        for r in pairs:require(float(r["lo"])<=float(r["delta"])<=float(r["hi"]),r)
    for k in ("confirm","result"):
        cases=csv(k+"_cases")
        for r in csv(k+"_strict"):
            require(0<=int(r["large"])<=int(r["joint"])<=int(r["task"])<=int(r["force"])<=int(r["n"]),r)
            require(sum(q["root"]==r["root"]and q["method"]==r["method"]for q in cases)==int(r["joint"]),r)
    for r in csv("ceiling_constraints"):
        require(sum(int(r[k])for k in ("no_option","unstable_condition","incompatible_future","missed","selected"))==int(r["n"]),r)
        require(int(r["repeat_eligible"])==int(r["missed"])+int(r["selected"]),r)
    for r in csv("errors_group"):
        require(int(r["lh_error"])-int(r["nr_error"])==int(r["corrected"])-int(r["introduced"]),r)
    for r in csv("trade_comparison"):
        require(abs(float(r["pooled_miss"])-int(r["missed"])/int(r["positive"]))<1.e-9,r)
        require(abs(float(r["pooled_alarm"])-int(r["false_count"])/int(r["negative"]))<1.e-9,r)
    for k in ("stress_scores","proof_cases","visit_scores","cases_scores"):
        for r in csv(k):
            require(int(r["large"])<=int(r["joint"])<=int(r["task"])<=int(r.get("n",r.get("futures"))),r)
    for row in csv("axis_pooled"):
        require(abs(int(row["miss"])/int(row["positive"])-float(row["miss_rate"]))<1.e-9,row)
        require(abs(int(row["alarm"])/int(row["other"])-float(row["alarm_rate"]))<1.e-9,row)
    for row in csv("test_scores"):
        require(abs(int(row["missed"])/int(row["positive"])-float(row["pooled_miss"]))<1.e-9,row)
        require(abs(int(row["alarms"])/int(row["other"])-float(row["pooled_alarm"]))<1.e-9,row)
    require(len(csv("test_paired"))==read("test_result")["comparisons"],"bootstrap size")
    for r in csv("tail_choices"):
        require(int(r["large"])<=int(r["joint"])<=int(r["upper_joint"])<=int(r["upper_task"]),r)
    for r in csv("tail_influence"):
        require(abs(float(r["lost"])/float(r["sum_actual"])-float(r["ratio"]))<1.e-9,r)
    require(max(read("cases_result")["errors"])<1.e-10,"energy identity")
    for q in read("data_result")["groups"].values():
        require(q["executed"]<=q["logical"]==q["n"]*3*12 and max(q["error"])<1.e-10,q)
    return sum(v["executed"]for v in read("data_result")["groups"].values())
def public():
    stages=table(STAGES);idx=table(INDEX);totals=load(TOTALS);files=public_files()
    require(count(stages,idx)==totals and totals["failures"]==REPLACED,"rollup")
    complete={r["stage"]for r in stages if r["state"]=="complete"}
    require(len(complete)==23 and len(files)==len(idx),"coverage")
    for r in stages:
        require(int(r["planned"])==sum(int(r[k])for k in ("signed","failed","blocked")),r["stage"])
        require((r["stage"]in complete and r["wrapper"]=="0")or(r["replacement"]in complete and r["wrapper"]=="1"),r["stage"])
    for p,r in zip(files,idx):
        require(TOP/r["file"]==p and digest(p)==r["sha256"]and int(r["bytes"])==p.stat().st_size,p.name)
        if r["kind"]=="aggregate":require(all(h.split("/")[0]in complete for h in r["origin"].split("|")),p.name)
        if r["kind"]=="figure":require(TOP/r["origin"]==SRC/"nr_figure.py" and (TOP/r["origin"]).is_file(),p.name)
    rows=validate_files(files+[INDEX,TOTALS,STAGES]);links=0
    for doc in REPORT.glob("nr_*.md"):
        for value in re.findall(r"\]\(([^)\s]+)\)",doc.read_text(encoding="utf8")):
            if value.startswith(("http:","https:","#")):continue
            dst=(doc.parent/unquote(value.split("#")[0])).resolve()
            require(dst.is_relative_to(TOP)and dst.exists(),(doc.name,value));links+=1
    print(json.dumps(dict(**totals,csv_rows=rows,local_links=links,data_runs=checks())))
if __name__=="__main__":
    if len(sys.argv)>1:
        require(sys.argv[1:]in (["--private"],["--freeze"],["--preview"]),"mode")
        private(sys.argv[1])
        if sys.argv[1]=="--preview":sys.exit()
    public()
