"""Verify JX aggregates and frozen receipts. Public mode needs the standard library only."""
from dx_registry import (require,load,table,tabular,validate_files,rollup,digest,TOP,SRC,REPORT)
from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict
import re,sys,json,hashlib
INDEX=REPORT/"jx_public_index.csv"
STAGES=REPORT/"jx_stages.csv"
TOTALS=REPORT/"jx_totals.json"
REPLACED={"jxcal":"jxcal2","jxomxfit":"jxomxfit2"}
def public_files():
    return sorted(p for p in REPORT.glob("jx_*")if p.suffix in (".json",".csv",".svg")
                  and p not in (INDEX,STAGES,TOTALS))+sorted([p for p in SRC.glob("*jx*.py")
                    if p.name.startswith(("jx_","mx_jx"))]+[SRC/"mx_flow.py",SRC/"mx_tmux.sh",SRC/"dx_after.py",SRC/"dx_registry.py"])

def stamp(a):
    return hashlib.sha256(json.dumps(sorted(a),ensure_ascii=True,separators=(",",":")).encode()).hexdigest()
def record(root,preview):
    from mx_flow import verify
    matching=defaultdict(list);stages=[];stored={}
    for p in sorted(root.glob("jx*/manifest.json")):
        home=p.parent;tag=home.name
        require(re.fullmatch("jx[a-z0-9_]+",tag),tag)
        state=load(home/"state.json")
        if preview and state["state"]=="active":continue
        done=state["state"]=="complete"
        issue=tag in REPLACED
        require(done or issue and state["state"]=="failed",tag)
        require(done!=issue and not state["running"]and not state["waiting"],tag)
        exits=list(root.glob(tag+".wrapper.??????.exit"))
        codes=sorted(int(e.read_text())for e in exits)
        require(codes==([0,2]if tag=="jxangles"else[int(issue)]),(tag,codes))
        if tag=="jxangles":
            fail=next(p for p in exits if int(p.read_text())==2)
            require("argument --gpus: invalid choice: 6"in fail.with_suffix(".log").read_text(),tag)
        require(len(list(root.glob(tag+".wrapper.??????")))==len(codes),tag)
        data=load(p);sources=[];deps=set();entries=[];jobs=0;times=[];ends=[]
        for path,sha in data["inputs"].items():
            file=Path(path)
            if file not in stored:stored[file]=digest(file)
            require(stored[file]==sha,(tag,file.name))
            if file.is_relative_to(TOP):sources.append([file.relative_to(TOP).as_posix(),sha])
            if file.is_relative_to(root):
                name=file.relative_to(root).parts[0]
                if name!=tag and re.fullmatch("(?:dx|jx)[a-z0-9_]+",name):deps.add(name)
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
        require(jobs==state["done"]and (done or not jobs),tag)
        stages.append(dict(stage=tag,state=state["state"],wrapper=int(issue),cli_rejected=len(codes)-1,planned=state["total"],
            signed=jobs,failed=len(state["failed"]),blocked=len(state["blocked"]),replacement=REPLACED.get(tag,""),
            outputs=len(entries),bytes=sum(v[2]for v in entries),first=min(times,default=""),last=max(ends,default=""),
            input_stages=" ".join(sorted(deps)),code_sha256=stamp(sources),files_sha256=stamp(entries)))
    idx=[]
    for p in public_files():
        sha=digest(p);kind="program"if p.parent==SRC else"figure"if p.suffix==".svg"else"aggregate"
        src=""if kind=="program"else"tools/r39/jx_figure.py"if kind=="figure"else"|".join(sorted(matching[sha]))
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
    v=table(REPORT/"jx_omx_by_record.csv")
    gr=table(REPORT/"jx_axis_summary.csv")
    rmse={a["method"]:float(a["vector_rmse_N"])for a in gr if a["panel"]=="represented"}
    require(len(v)>6 and round(rmse["NeuralActuator"],5)==1.08786 and round(rmse["linked"],5)==.90400,"OMX")
    for g,arms in (("clock",7),("pace",1),("fast",1)):
        meta=load(REPORT/f"jx_{g}_result.json")
        require(meta["packets"]==64*72*arms and meta["maximum_gap"]<1.e-7,g)
        if arms==7:
            rows=table(REPORT/"jx_clock_counts.csv")
            require(sum(int(r["late"])for r in rows)==meta["missed"]and len(rows)==arms,g)
            for r in rows:require(0<=int(r["applied"])<=int(r["accepted"])<=int(r["available"])<=int(r["n"]),g)
        else:
            require(0<=meta["applied"]<=meta["accepted"]<=meta["available"]<=meta["n"]==72,g)
            rows=table(REPORT/f"jx_{g}_results.csv")
            require(len(rows)==5 and rows[0]["reference"]=="self",g)
            for r in rows:
                require(0<=int(r["large"])<=int(r["timely_joint"])<=int(r["joint"])<=int(r["task"])<=int(r["kinematic"])<=int(r["force"])<=meta["n"],r)
                require(0<=int(r["over5"])<=int(r["burden"])<=meta["n"]-int(r["joint"]),r)
    for k in ("NeuralActuator","linked","informed","project"):
        data=[r for r in v if r["method"]==k and r["window"]=="official_stream"]
        require(len(data)==6 and len({r["direction"]for r in data})==6 and sum(int(r["n"])for r in data)==3634,k)
        require(abs(sum(float(r["vector_rmse_N"])for r in data)/6-rmse[k])<1.e-10,k)
    matrix=load(REPORT/"jx_matrix_result.json")
    for group in matrix["groups"].values():
        require(sum(group["families"])==group["parents"] and group["parents"]*(2*matrix["columns"]+1)==group["calls"],group)
    scores={r["method"]:float(r["force_N"])for r in table(REPORT/"jx_state_scores.csv")if r["group"]=="all"}
    for r in table(REPORT/"jx_state_pairs.csv"):
        if r["group"]=="all" and r["metric"]=="force_N":
            require(abs(scores[r["method"]]-scores[r["reference"]]-float(r["delta"]))<1.e-10 and int(r["n"])==384,r)
    for name in ("limits","orient"):
        tab=table(REPORT/f"jx_{name}_menu.csv")
        meta=load(REPORT/f"jx_{name}_result.json")
        require(len(tab)==5*(meta["methods"]+1),name)
        for r in tab:require(2*int(r["both"])<=int(r["passes"])<=int(r["futures"])==2*int(r["n"]),r)
        best={r["metric"]:int(r["passes"])for r in tab if r["method"]=="hindsight"}
        require(best["large"]<=best["joint"]==meta["hindsight"]<=min(best["task_rms"],best["task_peak"])<=best["task"],name)
    return round(100*(1.-rmse["linked"]/rmse["NeuralActuator"]),2)
def public():
    stages=table(STAGES);idx=table(INDEX);totals=load(TOTALS);files=public_files()
    require(count(stages,idx)==totals and totals["failures"]==REPLACED,"rollup")
    complete={r["stage"]for r in stages if r["state"]=="complete"}
    require(len(complete)==25 and len(files)==len(idx),"coverage")
    for r in stages:
        require(int(r["planned"])==sum(int(r[k])for k in ("signed","failed","blocked")),r["stage"])
        require((r["stage"]in complete and r["wrapper"]=="0")or(r["replacement"]in complete and r["wrapper"]=="1"),r["stage"])
    for p,r in zip(files,idx):
        require(TOP/r["file"]==p and digest(p)==r["sha256"]and int(r["bytes"])==p.stat().st_size,p.name)
        if r["kind"]=="aggregate":require(all(h.split("/")[0]in complete for h in r["origin"].split("|")),p.name)
        if r["kind"]=="figure":require(TOP/r["origin"]==SRC/"jx_figure.py" and (TOP/r["origin"]).is_file(),p.name)
    rows=validate_files(files+[INDEX,TOTALS,STAGES]);links=0
    for doc in REPORT.glob("jx_*.md"):
        for value in re.findall(r"\]\(([^)\s]+)\)",doc.read_text(encoding="utf8")):
            if value.startswith(("http:","https:","#")):continue
            dst=(doc.parent/unquote(value.split("#")[0])).resolve()
            require(dst.is_relative_to(TOP)and dst.exists(),(doc.name,value));links+=1
    print(json.dumps(dict(**totals,csv_rows=rows,local_links=links,omx_relative_percent=checks())))
if __name__=="__main__":
    if len(sys.argv)>1:
        require(sys.argv[1:]in (["--private"],["--freeze"],["--preview"]),"mode")
        private(sys.argv[1])
        if sys.argv[1]=="--preview":sys.exit()
    public()
