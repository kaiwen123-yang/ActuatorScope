"""Regenerate the P30 two-cohort interval plot using only published CSVs."""
from pathlib import Path
import argparse,csv,xml.etree.ElementTree as ET
from p26_score import RES


def plot():
    with (RES/"p30_repeat_pairs.csv").open(encoding="utf8") as f:
        data={(r["panel"],r["model"],r["metric"]):r for r in csv.DictReader(f) if r["reference"].startswith("track")}
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 505" width="1200" height="505" role="img">',
         '<title>P30 组合代价对照，下降为正，误差线为 95% 配对区间</title>',
         '<rect width="1200" height="505" fill="#f5f8fb"/>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Arial,sans-serif">']
    def text(x,y,v,size=16,col="#182e43",bold=400,anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{bold}" text-anchor="{anchor}">{v}</text>')
    def line(x,y,a,b,col,width=1):
        out.append(f'<path d="M{x:.2f} {y} L{a:.2f} {b}" fill="none" stroke="{col}" stroke-width="{width}"/>')
    text(35,44,"P30    |    每 17 ms 重选，增加电流与饱和代价后的变化",27,bold=700)
    text(35,76,"两批独立仿真，各 256 个父样本。点是平均下降量，横线是 95% 配对区间，零在每列左端。",16,"#46617c")
    out.append('<rect x="23" y="101" width="1154" height="315" rx="12" fill="#fff"/>')
    cols=[("跟踪 RMS 下降","tracking_mrad",.25,1.,"mrad"),("峰值绝对 Iq 下降","peak_iq_A",.18,1.,"A"),
          ("饱和占比下降","saturation",2.,100.,"个百分点")]
    text(40,138,"模拟根 / 反馈年龄",17,bold=700)
    for j,(name,metric,limit,factor,unit) in enumerate(cols):
        start=232+j*315
        text(start,138,name,17,bold=700)
        text(start,164,"0",14,"#566f87")
        text(start+195,164,f"{limit:g} {unit}",14,"#566f87",anchor="end")
        line(start,177,start,391,"#8197ac")
        line(start+195,177,start+195,391,"#d5e1ec")
        for n,(tag,age) in enumerate([("check1",2),("check2",2),("check1",20),("check2",20)]):
            r=data[tag,f"combo{age}",metric]
            y=202+53*n
            val,lo,hi=[-float(r[k])*factor for k in ("difference","hi","lo")]
            assert 0<lo<val<hi<limit
            color="#00786b" if age==2 else "#3159ac"
            if not j:text(40,y+6,f"3012210{6+int(tag[-1])} / {age} ms",16,color,600)
            def pos(q):return start+195*q/limit
            line(start,y,start+195,y,"#dce5ec")
            line(pos(lo),y,pos(hi),y,color,3)
            for edge in (lo,hi):line(pos(edge),y-5,pos(edge),y+5,color,2)
            out.append(f'<circle cx="{pos(val):.2f}" cy="{y}" r="6" fill="{color}"/>')
            text(start+209,y+6,f"{val:.3f}",17,color,700)
    text(36,448,"与只考虑跟踪的同一控制器相比。每列单位与横轴上限不同，数值来自同一批父的配对差。",15,"#415976")
    text(36,477,"两批短反馈年龄下仍有 5 和 1 个父的跟踪、峰值电流同时变差。仅为仿真，不能作为实机限流保证。",15,"#415976")
    out.append("</g></svg>")
    body="\n".join(out)+"\n"
    ET.fromstring(body)
    return body


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args();path=RES/"p30_repeat.svg"
    if a.write:path.write_text(plot(),encoding="utf8")
    assert path.read_text(encoding="utf8")==plot()
    print("PASS intervals and SVG")
