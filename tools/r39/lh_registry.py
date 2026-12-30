"""Verify LH aggregates and frozen receipts. Public mode needs the standard library only."""
from dx_registry import (require,load,table,tabular,validate_files,rollup,digest,TOP,SRC,REPORT)
from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict
import re,sys,json,hashlib
INDEX=REPORT/"lh_public_index.csv"
STAGES=REPORT/"lh_stages.csv"
TOTALS=REPORT/"lh_totals.json"
REPLACED={}
PARTIAL={}
def public_files():
    return sorted(p for p in REPORT.glob("lh_*")if p.suffix in (".json",".csv",".svg")
                  and p not in (INDEX,STAGES,TOTALS))+sorted([p for p in SRC.glob("*lh*.py")
                    if p.name.startswith(("lh_","mx_lh"))]+[SRC/"mx_flow.py",SRC/"mx_tmux.sh",SRC/"dx_after.py",SRC/"dx_registry.py",SRC/"jx_figure.py"])

def stamp(a):
    return hashlib.sha256(json.dumps(sorted(a),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
def record(root,preview):
    from mx_flow import verify
    matching=defaultdict(list);stages=[];stored={}
    for p in sorted(root.glob("lh*/manifest.json")):
        home=p.parent;tag=home.name
        require(re.fullmatch("lh[a-z0-9_]+",tag),tag)
        state=load(home/"state.json")
        if preview and state["state"]=="active":continue
        done=state["state"]=="complete"
        issue=tag in REPLACED
        require(done or issue and state["state"]=="failed",tag)
        require(done!=issue and not state["running"]and not state["waiting"],tag)
        exits=list(root.glob(tag+".wrapper.??????.exit"))
        codes=sorted(int(e.read_text())for e in exits)
        require(codes==[int(issue)],(tag,codes))
        require(not issue and done and state["done"]==state["total"],tag)
        require(len(list(root.glob(tag+".wrapper.??????")))==len(codes),tag)
        data=load(p);sources=[];deps=set();entries=[];jobs=0;times=[];ends=[]
        for path,sha in data["inputs"].items():
            file=Path(path)
            if file not in stored:stored[file]=digest(file)
            require(stored[file]==sha,(tag,file.name))
            if file.is_relative_to(TOP):sources.append([file.relative_to(TOP).as_posix(),sha])
            if file.is_relative_to(root):
                name=file.relative_to(root).parts[0]
                if name!=tag and re.fullmatch("(?:dx|jx|kv|lh)[a-z0-9_]+",name):deps.add(name)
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
        src=""if kind=="program"else"tools/r39/lh_figure.py"if kind=="figure"else"|".join(sorted(matching[sha]))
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
    require(s["failures"]==REPLACED and s["completed"]==18,"incomplete inventory")
    data={INDEX:tabular(idx),STAGES:tabular(stages),TOTALS:json.dumps(s,sort_keys=True,indent=2)+"\n"}
    if mode=="--freeze":
        require(not any(p.exists()for p in data),"catalog exists")
        for p,t in data.items():p.write_bytes(t.encode())
    else:
        for p,t in data.items():require(p.read_bytes()==t.encode(),p.name)

def checks():
    def read(name):return load(REPORT/("lh_"+name+".json"))
    def csv(name):return table(REPORT/("lh_"+name+".csv"))
    for k in ("clock","dense","quiet"):
        q=read(k+"_result")
        require(q["n"]==72 and q["packets"]==64*q["n"] and q["max_gap"]<1.e-7,k)
        require(0<=q["applied"]<=q["accepted"]<=72 and q["on_time"]<=72 and sum(q["choices"])==72,k)
        times={r["section"]:r for r in csv(k+"_times")}
        require(int(times["elapsed"]["over50"])==q["late"],k)
        for r in csv(k+"_results"):
            require(0<=int(r["large"])<=int(r["timely_joint"])<=int(r["joint"])<=int(r["task"])<=int(r["kinematic"])<=int(r["force"])<=72,r)
            require(int(r["joint"])+int(r["burden"])<=72,r)
    for k in ("score","risk","rank","roc","covar","confirm","judge","grid"):
        q=read(k+"_result")
        pairs=csv(k+"_pairs")
        require(len(pairs)==q["tests"],k)
        for r in pairs:require(float(r["lo"])<=float(r["delta"])<=float(r["hi"]),r)
    for r in csv("risk_scores"):
        require(int(r["points"])==sum(int(r[k])for k in ("increase","decrease","unchanged")),r)
        require(int(r["increase"])>=int(r["misses"])>=0 and int(r["points"])-int(r["increase"])>=int(r["alarms"]),r)
        require(abs(1.-.5*(float(r["miss"])+float(r["alarm"]))-float(r["balanced_accuracy"]))<1.e-8,r)
    for r in csv("covar_decomposition"):
        require(abs(float(r["changed_mse"])+float(r["base_mse"])-2.*float(r["cross"])-float(r["effect_mse"]))<1.e-8,r)
    for k in ("confirm","judge","grid"):
        for r in csv(k+"_strict"):
            require(0<=int(r["large"])<=int(r["joint"])<=int(r["task"])<=int(r["force"])<=int(r["n"]),r)
    for r in csv("multi_ceiling"):
        require(0<=int(r["common_slot"])<=int(r["independent_seeds"])<=int(r["some_seed"])<=72,r)
    w=csv("confirm_exceptions")
    require(len(w)==read("confirm_result")["witnesses"],"witnesses")
    for r in csv("confirm_strict"):
        picks=[t for t in w if t["cohort"]==r["cohort"]and t["method"]==r["method"]]
        require(len(picks)==int(r["joint"])and sum(float(v["min_slide_drop_N"])>.01 for v in picks)==int(r["large"]),r)
    for r in csv("choice_menu"):require(int(r["feasible"])==int(r["missed"])+int(r["actual"]),r)
    for r in csv("stress_cases"):require(int(r["large"])<=int(r["joint"])<=int(r["task"])<=int(r["force"])<=16,r)
    for r in csv("equal_summary"):
        items=[a for a in csv("equal_detail")if a["group"]==r["group"]and a["method"]==r["method"]]
        require(len(items)==12 and abs(sum(float(a["vector_rmse_N"])for a in items)/12.-float(r["vector_rmse_N"]))<1.e-8,r)
    return sum(t["actual"]for t in read("pool_result")["splits"].values())
def public():
    stages=table(STAGES);idx=table(INDEX);totals=load(TOTALS);files=public_files()
    require(count(stages,idx)==totals and totals["failures"]==REPLACED,"rollup")
    complete={r["stage"]for r in stages if r["state"]=="complete"}
    require(len(complete)==18 and len(files)==len(idx),"coverage")
    for r in stages:
        require(int(r["planned"])==sum(int(r[k])for k in ("signed","failed","blocked")),r["stage"])
        require((r["stage"]in complete and r["wrapper"]=="0")or(r["replacement"]in complete and r["wrapper"]=="1"),r["stage"])
    for p,r in zip(files,idx):
        require(TOP/r["file"]==p and digest(p)==r["sha256"]and int(r["bytes"])==p.stat().st_size,p.name)
        if r["kind"]=="aggregate":require(all(h.split("/")[0]in complete for h in r["origin"].split("|")),p.name)
        if r["kind"]=="figure":require(TOP/r["origin"]==SRC/"lh_figure.py" and (TOP/r["origin"]).is_file(),p.name)
    rows=validate_files(files+[INDEX,TOTALS,STAGES]);links=0
    for doc in REPORT.glob("lh_*.md"):
        for value in re.findall(r"\]\(([^)\s]+)\)",doc.read_text(encoding="utf8")):
            if value.startswith(("http:","https:","#")):continue
            dst=(doc.parent/unquote(value.split("#")[0])).resolve()
            require(dst.is_relative_to(TOP)and dst.exists(),(doc.name,value));links+=1
    print(json.dumps(dict(**totals,csv_rows=rows,local_links=links,pool_episodes=checks())))
if __name__=="__main__":
    if len(sys.argv)>1:
        require(sys.argv[1:]in (["--private"],["--freeze"],["--preview"]),"mode")
        private(sys.argv[1])
        if sys.argv[1]=="--preview":sys.exit()
    public()
