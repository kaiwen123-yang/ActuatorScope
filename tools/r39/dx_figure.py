"""Rebuild the DX evidence plots from public tables, using the standard library only."""
import argparse
import csv
from html import escape
from pathlib import Path
from xml.etree import ElementTree

REPORT=Path(__file__).resolve().parents[2]/"experiments/r39"
INK="#112C3B"
BLUE="#184879"
TEAL="#007469"
MINT="#D8EFE6"
RUST="#A34423"
OCHRE="#AD571E"
MUTED="#4F6270"
HAIR="#D8E0E4"
PALE="#F1F5F6"
WHITE="#FFFFFF"

def single(file,**where):
    with (REPORT/file).open(encoding="utf8",newline="")as stream:
        records=[a for a in csv.DictReader(stream)if all(a[k]==str(v)for k,v in where.items())]
    if len(records)!=1:raise ValueError((file,where,len(records)))
    return records[0]

def req(value):
    if not value:raise ValueError("plot input validation failed")

class Canvas:
    def __init__(self,height,tag,title,subtitle,desc):
        self.height=height
        self.raw=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="{height}" viewBox="0 0 1240 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<g font-family="DejaVu Sans,Arial,sans-serif">']
        self.rect(0,0,1240,height,WHITE)
        self.rect(0,0,1240,6,TEAL)
        self.text(48,45,tag,16,TEAL,700)
        self.text(1192,45,"ACTUATORSCOPE   /   R39",16,MUTED,700,"end")
        self.text(48,94,title,34,INK,700)
        self.text(48,131,subtitle,19,MUTED)
    def text(self,x,y,s,n=17,color=INK,bold=400,place="start"):
        self.raw.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{n}" text-anchor="{place}" font-weight="{bold}" fill="{color}">{escape(str(s))}</text>')
    def rect(self,x,y,w,h,color,r=0):
        req(w>=0 and h>=0)
        self.raw.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{color}"/>')
    def dot(self,x,y,r,c):
        self.raw.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}"/>')
    def line(self,x,y,a,b,c=HAIR,w=1):
        self.raw.append(f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{a:.2f}" y2="{b:.2f}" stroke="{c}" stroke-width="{w}"/>')
    def emit(self,foot):
        self.line(48,self.height-61,1192,self.height-61)
        self.text(48,self.height-26,foot,15,MUTED)
        data="\n".join(self.raw+["</g>","</svg>",""])
        ElementTree.fromstring(data)
        return data.encode("utf8")

def differences():
    c=Canvas(762,"01    /    B    ·    STATE ESTIMATION","What changes under matched calibration?",
          "B with high-pass correction minus each comparator. Negative values mean smaller errors for B.",
          "Mean paired error differences and simultaneous intervals for current force and the drive by command effect.")
    c.text(48,195,"Comparator",20,INK,700)
    c.text(346,195,"Force error   /   mN",19,INK,700)
    c.text(787,195,"Drive × command error   /   mN",19,INK,700)
    cases=[("gru_high20","GRU + same correction"),("linear_high20","Linear + same correction"),
           ("features_high20","Features + same correction"),("frozen_original","B without correction"),
           ("frozen_interaction","B with full correction"),("frozen_half","B with half correction"),("blend","Equal B / GRU blend")]
    positions=[269,324,379,451,506,561,616]
    for y in positions[:3]:c.rect(36,y-25,1168,50,PALE,5)
    c.line(48,415,1192,415)
    for y,(_,title) in zip(positions,cases):c.text(48,y+6,title,17,INK)
    for col,(name,left,span,ticks)in enumerate((("force_N",346,312,[-30,-20,-10,0,10]),
                                                ("drive_command_N",787,312,[-10,-7.5,-5,-2.5,0,2.5,5]))):
        def at(q):return left+span*(q-ticks[0])/(ticks[-1]-ticks[0])
        for k in ticks:
            c.line(at(k),238,at(k),643,INK if k==0 else HAIR,1.6 if k==0 else 1)
            c.text(at(k),227,f"{k:g}",15,MUTED,400,"middle")
        for y,(reference,_)in zip(positions,cases):
            r=single("dx_head_pairs.csv",group="all",method="frozen_high20",reference=reference,metric=name)
            lo,m,hi=(float(r[key])*1000 for key in ("lo","delta","hi"))
            req(ticks[0]<=lo<=m<=hi<=ticks[-1]and int(r["n"])==384)
            color=TEAL if hi<0 else RUST if lo>0 else MUTED
            c.line(at(lo),y,at(hi),y,color,3)
            for a in (lo,hi):c.line(at(a),y-6,at(a),y+6,color,2)
            c.dot(at(m),y,6,color)
            c.text(left+402,y+6,f"{m:+.2f}",17,color,700,"end")
    for x,color,name in ((48,TEAL,"Lower for B"),(264,RUST,"Higher for B"),(483,MUTED,"Interval includes zero")):
        c.dot(x+6,671,6,color);c.text(x+22,677,name,16,MUTED)
    c.text(1192,677,"Mean and adjusted 95% interval",16,MUTED,400,"end")
    return c.emit("DX71   /   Simulation   ·   384 independent systems   ·   456 paired comparisons   ·   1 mN = 0.001 N   ·   dx_head_pairs.csv")

def surviving():
    c=Canvas(780,"02    /    A + B + C    ·    EXECUTED ALTERNATIVES","Where does the feasible set disappear?",
        "Cases with at least one qualifying plan. Each step retains every requirement from the previous step.",
        "Three candidate commands under three future drive changes in each of 96 synthetic systems. No extra probe.")
    cases=[("reserved","Same B feedback",TEAL),("local","Local identification",BLUE),("positive","One-sided feedback",OCHRE)]
    for x,(_,label,color)in zip((48,390,755),cases):
        c.rect(x,160,18,18,color,3);c.text(x+30,176,label,18,INK,700)
    data=[single("dx_valueaudit_funnel.csv",menu="natural",reference=name)for name,_,_ in cases]
    labels=(("force","Force tracking","Full task and sliding phase"),("motion","Position","Add path tracking"),
            ("task","Contact quality","Add peak, release and loss"),("joint","All requirements","Add per-axis comparisons"))
    left=346;scale=(1160-left)/288
    for j in (0,48,96,144,192,240,288):
        x=left+scale*j;c.line(x,225,x,621);c.text(x,214,str(j),15,MUTED,400,"middle")
    for j,(field,label,detail)in enumerate(labels):
        y=266+j*101
        c.text(48,y-2,label,19,INK,700);c.text(48,y+23,detail,15,MUTED)
        for i,(v,(_,_,color))in enumerate(zip(data,cases)):
            z=int(v[field]);b=y-30+i*23
            req(0<=z<=288 and int(v["conditions"])==288)
            if z:c.rect(left,b,scale*z,16,color,2)
            c.text(left+scale*z+10,b+14,z,16,color,700)
    c.rect(36,635,1168,66,MINT,8)
    changed=single("dx_valueaudit_changed.csv",preparation="natural",reference="reserved",group="all")
    req(int(changed["masked"])+int(changed["gained"])-int(changed["lost"])==int(changed["read"]))
    c.text(52,676,f'{changed["switched"]} changes of plan',21,TEAL,700)
    c.text(364,676,f'{changed["gained"]} gains    /    {changed["lost"]} losses    /    {changed["retained"]} retained',19,INK)
    c.text(1180,676,f'{changed["masked"]} → {changed["read"]} strict passes',20,INK,700,"end")
    return c.emit("DX74   /   96 simulated systems × 3 drive settings   ·   Three candidates without a probe   ·   dx_valueaudit_funnel.csv")
def timing():
    c=Canvas(718,"03    /    C    ·    SOFTWARE TIMING","Can a plan arrive before its command slot?",
             "Planning latency from the 950 ms observation. Feedback continues every 50 ms.",
             "Completion times and control outcomes against a static-force feedback loop, in simulation.")
    rows=(("curve_now","Curve",9),("curve_3","Curve",3),("grid_5","Grid",9),("curve_5","Curve",9),
          ("shape_5","Spatial",9),("curve_7","Curve",9))
    c.rect(48,164,16,16,TEAL,2);c.text(76,178,"Median",16,MUTED)
    c.line(230,172,266,172,BLUE,3);c.line(266,164,266,180,BLUE,2);c.text(277,178,"95th percentile",16,MUTED)
    c.line(496,162,496,182,RUST,3);c.text(510,178,"Available window",16,MUTED)
    c.text(1192,178,"Counts out of 72 systems",16,MUTED,400,"end")
    for x,s in ((48,"Input"),(194,"Cases"),(291,"Slot"),(917,"Ready"),(1032,"Used"),(1184,"Strict")):
        c.text(x,231,s,17,INK,700,"start"if x==48 else "end")
    left=332;scale=1.10
    for n in (0,100,200,300,400):
        c.text(left+n*scale,231,f"{n}",15,MUTED,400,"middle")
        c.line(left+n*scale,250,left+n*scale,579)
    c.text(820,231,"ms",15,MUTED,400,"end")
    for i,(method,caption,count)in enumerate(rows):
        y=277+i*55
        a=single("dx_issue_counts.csv",method=method)
        t=single("dx_issue_timing.csv",method=method,segment="elapsed_from_due_ms")
        d=single("dx_issue_performance.csv",method=method,reference="static")
        med,p95,budget=float(t["median_ms"]),float(t["p95_ms"]),float(a["plan_budget_ms"])
        req(0<=med<=p95<455 and int(a["n"])==72 and int(a["scenarios"])==count)
        c.text(48,y+6,caption,17,INK,700)
        c.text(194,y+6,count,17,MUTED,400,"end")
        c.text(291,y+6,int(budget),17,RUST,700,"end")
        c.line(left+med*scale,y,left+p95*scale,y,BLUE,3)
        c.line(left+p95*scale,y-8,left+p95*scale,y+8,BLUE,2)
        c.rect(left+med*scale-7,y-7,14,14,TEAL,2)
        c.line(left+budget*scale,y-17,left+budget*scale,y+17,RUST,3)
        for x,v in ((917,a["ready"]),(1032,a["applied"]),(1184,d["both_on_time"])):
            c.text(x,y+6,v,18,TEAL if x==1184 else INK,700,"end")
    c.text(48,607,"Ready includes the 2 ms dispatch guard. Used requires an actual edit. Strict also requires both loops on time.",17,MUTED)
    c.text(48,635,"The comparison above uses static feedback. Strict count versus local or one-sided feedback was zero in every row.",16,INK,700)
    return c.emit("DX75   /   Software clock, simulated contact   ·   dx_issue_counts.csv   ·   dx_issue_timing.csv   ·   dx_issue_performance.csv")

def prefix_limit():
    c=Canvas(768,"04    /    A + C    ·    TIME AVAILABLE TO INTERVENE","When is an improvement already impossible?",
          "B before the first edit, compared with a complete local-identification run. All later costs are set to zero.",
          "The immutable part of a trajectory can already violate a full-run bound. A case can fail several tests.")
    rows=[single("dx_prefixbarrier_history.csv",method="reserved",reference="local",ms=v)for v in range(500,1800,50)]
    req(all(int(r["conditions"])==288 for r in rows))
    fields=(("any","Any condition",INK),("load","Actuator load",TEAL),("contact","Contact quality",RUST))
    for x,(_,title,col)in zip((64,310,558),fields):
        c.line(x,180,x+32,180,col,4);c.text(x+45,186,title,17,INK)
    X=lambda v:91.+(v-500)*.57
    Y=lambda v:598.-v*1.19
    c.rect(X(1000),Y(288),X(1250)-X(1000),Y(0)-Y(288),PALE)
    for q in (0,48,96,144,192,240,288):
        c.line(X(500),Y(q),X(1750),Y(q))
        c.text(X(500)-15,Y(q)+5,q,15,MUTED,400,"end")
    for t in (500,750,1000,1250,1500,1750):
        c.text(X(t),629,t,16,MUTED,400,"middle")
    c.text((X(500)+X(1750))*.5,664,"Earliest effective edit  /  ms",17,INK,700,"middle")
    c.text(X(500),230,"Excluded cases out of 288",16,MUTED)
    for t in (1000,1250):c.line(X(t),Y(288),X(t),Y(0),MUTED,1.5)
    c.text(X(1125),230,"250 ms",16,INK,700,"middle")
    for key,title,col in fields:
        points=[(X(int(d["ms"])),Y(int(d[key])))for d in rows]
        for (x,y),(z,w)in zip(points,points[1:]):c.line(x,y,z,w,col,3)
        for t in (950,1100,1250,1500):
            x,y=points[(t-500)//50]
            c.dot(x,y,4.4,col)
    cut=rows[15]
    req(int(cut["ms"])==1250)
    c.rect(850,197,342,472,PALE,10)
    c.text(877,242,"At 1250 ms",22,INK,700)
    c.text(877,318,cut["any"]+" / 288",40,INK,700)
    c.text(877,351,"already excluded",19,INK)
    c.line(878,381,1164,381)
    for i,(k,d,col)in enumerate((("load","Load",TEAL),("contact","Contact",RUST),("tracking","Tracking",INK),("position","Position",INK))):
        c.text(877,427+i*47,d,19,col,700)
        c.text(1161,427+i*47,cut[k],19,col,700,"end")
    c.text(877,634,"Categories can overlap.",16,MUTED)
    c.text(48,690,"The drive can change at 1000 ms. Four subsequent observations are available before the 1250 ms command.",16,INK)
    return c.emit("DX76   /   Retrospective necessary condition   ·   96 simulated systems × 3 drive settings   ·   dx_prefixbarrier_history.csv")

def outputs():
    return {"dx_force.svg":differences(),"dx_feasible.svg":surviving(),"dx_latency.svg":timing(),
            "dx_prefix.svg":prefix_limit()}

def main():
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group()
    group.add_argument("--write",action="store_true",help="Create new SVG files. Existing files are never overwritten.")
    group.add_argument("--check",action="store_true",help="Compare with the archived SVG files (default).")
    arg=p.parse_args()
    data=outputs()
    if arg.write:
        req(not any((REPORT/name).exists()for name in data))
        for k,b in data.items():
            with (REPORT/k).open("xb")as f:f.write(b)
    for k,b in data.items():
        if (REPORT/k).read_bytes()!=b:raise ValueError(k)
        print("verified",k,len(b))
if __name__=="__main__":main()
