"""Render an accessible, data-linked static SVG for the GitHub research index."""
from pathlib import Path
import csv,sys
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET
R=Path(__file__).resolve().parents[2]/"experiments/r39"

def rows(name,**which):
    with (R/f"mx_{name}.csv").open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in which.items())]

def render():
    ink="#112839";mute="#405c70";teal="#057b72";red="#b64824";blue="#345983";pale="#e4edf2"
    svg=['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 1140 722">',
         '<title id="title">制动与接触两个仿真结果</title>',
         '<desc id="desc">同一组制动试验，加入剩余运动验收会减少合格改善。接触试验中小减压全程力误差更低，但有失压代价。</desc>',
         '<g font-family="system-ui, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def box(x,y,w,h,c,r=0):
        assert 0<=x<=1140-w and 0<=y<=722-h
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')
    def txt(x,y,s,fs=19,c=ink,b=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{fs}" font-weight="{b}" fill="{c}" text-anchor="{anchor}">{escape(str(s))}</text>')
    box(0,0,1140,722,"#f5f8fa")
    box(0,0,1140,80,ink)
    txt(32,50,"关节预报改善后，控制还能保留多少收益？",27,"#ffffff",650)
    txt(1106,49,"MX    /    六轴开发仿真",18,"#d1e9ea",600,"end")
    box(24,99,1092,302,"#ffffff",12)
    txt(48,139,"01     制动时，动作要在交还反馈后仍然合格",23,ink,650)
    txt(48,171,"96 个姿态与驱动组合，各取两个决策点。模型匹配、无噪声。每格分母均为 192。",17,mute)
    xs=(367,639,921)
    for x,s in zip(xs,("200 ms","再查 550 ms","再查至任务结束")):txt(x,211,s,18,mute,600,"middle")
    specs=(("仅优化首段","transfer","library",("wins_200","wins_all",None),blue),
           ("联合优化前两窗","horizon","old_dense",("win200","win550","win_all"),red),
           ("加入剩余全程","horizon","consensus",("win200","win550","win_all"),teal))
    for j,(s,tab,tag,keys,color) in enumerate(specs):
        v=rows(tab,**({"mode":"exact","method":tag}))[0]
        y=242+46*j
        txt(48,y+6,s,19,ink,550)
        assert int(v["n"])==192
        for x,k in zip(xs,keys):
            n=int(v[k] if k else rows("ret_mean",mode="exact",label="old")[0]["win_tail"])
            box(x-104,y-7,159,14,pale,3)
            if n:box(x-104,y-7,round(159*n/192,2),14,color,2)
            txt(x+99,y+7,n,20,color,700,"end")
    txt(48,378,"合格要求跟踪改善、每轴电流与轴矩不增加，两种积分步长都须通过。各行计算预算不同。",16,mute)
    box(24,419,1092,277,"#ffffff",12)
    txt(48,458,"02     接触时，最准确的辨识未必带来最好的整段控制",23,ink,650)
    txt(48,488,"另一组 96 个仿真父，三档刚度，成对预载。物理修订网络与持续载荷更新。",17,mute)
    for x,s in zip((302,646,942),("预载误差 N","全程力 RMS N","近零力累计 ms")):txt(x,527,s,18,mute,600,"middle")
    v=rows("offset_means",policy="memory",estimate="structured")
    for j,(k,tag,color) in enumerate((("build","常规建压",blue),("small","小减压",teal),("release","大减压",red))):
        r=next(row for row in v if row["prep"]==k)
        y=557+j*39
        txt(48,y+7,tag,19,ink,550)
        for x,field,limit,scale in zip((302,646,942),("load_error","full","zero_ms"),(.7,.8,300.),(3,3,1)):
            value=float(r[field])
            box(x-115,y-7,155,14,pale,3)
            if value:box(x-115,y-7,round(value/limit*155,2),14,color,2)
            txt(x+117,y+6,f"{value:.{scale}f}",19,color,700,"end")
    txt(48,675,"各列从零起、量纲独立。小减压仍有峰值和关节负担代价。两组实验都不代表实物验证。",16,mute)
    svg+=["</g>","</svg>"]
    s="\n".join(svg)+"\n"
    ET.fromstring(s)
    return s

if __name__=="__main__":
    path=Path(sys.argv[1])
    with path.open("x",encoding="utf-8")as fp:fp.write(render())
