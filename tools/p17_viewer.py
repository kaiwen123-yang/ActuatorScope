"""Build an offline viewer from the 10 preidentified simulated extremes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
PAGE=ROOT/"docs/P17闭环误差复演.html"


def records():
    names=dict(validation="验证",nominal="原工况",inertia="增惯量",friction="增摩擦",both="双偏移")
    examples=[]
    with (OUT/"p17_cases.csv").open(encoding="utf8") as stream, np.load(
            OUT/"p17_cases.npz", allow_pickle=False) as data:
        for entry in csv.DictReader(stream):
            p=entry["panel"]
            key=p+"_"+entry["case"]
            a,b=int(entry["a"]),int(entry["b"])
            indices=[a,b,7+a,7+b]
            u=data[key+"_a"][indices]
            y=data[key+"_y"][indices]*1000
            r=data[key+"_ref"]*1000
            scores=np.sqrt(((y-r)**2).mean(1))
            expected=[float(entry[k]) for k in ("gn4","first_grid","then_grid","grid")]
            np.testing.assert_allclose(scores,expected,rtol=0,atol=1e-6)
            title=names[p]+" · "+("最大退步" if entry["case"]=="loss" else "最大改善")
            examples.append(dict(key=key,title=title,parent=int(entry["parent"]),slot=int(entry["slot"]),
                task=entry["task"],rms=scores.round(4).tolist(),u=u.tolist(),
                lines=np.vstack([r,y]).round(4).tolist(),
                delta=[float(entry[k]) for k in ("first_delta","continuation_delta","interaction","total")]))
    assert len(examples)==10
    return sorted(examples,key=lambda r:r["key"]!="nominal_loss")


HTML="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ActuatorScope · 200 ms 闭环复演</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f3;color:#152e36;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:30px 24px}header,.bar,.config,.key{display:flex;align-items:center;gap:15px;flex-wrap:wrap;justify-content:space-between}
header{color:#14695f;letter-spacing:.07em;font-size:13px;font-weight:700}header span{font-weight:500;letter-spacing:0}
h1{font-size:clamp(25px,4vw,35px);line-height:1.23;letter-spacing:-.03em;margin:18px 0 10px}
p{color:#47616a;margin:5px 0 14px}select,button{font:inherit;border:1px solid #b8c9c9;border-radius:7px;background:white;color:inherit;padding:7px 10px}
select{max-width:100%;font-weight:600}.bar{margin:18px 0 12px}.config{justify-content:start}button{cursor:pointer}
.card{background:#fff;border:1px solid #dce4e1;border-radius:14px;margin:14px 0;padding:18px 21px}h2{font-size:17px;margin:0 0 8px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.tile{padding:13px 16px;border-radius:9px;background:#fff;border:1px solid #dce4e1}
.tile:last-child{background:#153d44;color:white}.tile strong{display:block;font-size:clamp(21px,3vw,30px);font-weight:600}.harm{color:#ab3a27}.better{color:#06735b}
.small,small{color:#526870;font-size:13px}.key{justify-content:start;gap:8px 15px;font-size:13px}.key label{cursor:pointer;display:inline-flex;align-items:center;gap:4px}
svg{display:block;width:100%;height:auto}svg text{font:12px system-ui;fill:#48616a}
input{accent-color:#007f75}input[type=range]{min-width:100px;flex:1}.readout{display:flex;gap:14px;align-items:center}output{width:65px;font-weight:700}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}th,td{padding:7px;border-bottom:1px solid #e8eceb}
td:first-child,th:first-child{text-align:left}table b{font-variant-numeric:tabular-nums;letter-spacing:.23em;font-family:monospace}
mark{background:#ffda92;padding:3px 0}a{color:#006d66}footer{padding-bottom:20px}#meta{font-size:14px;color:#48616a}
@media(max-width:650px){main{padding:18px 12px}.grid{grid-template-columns:1fr 1fr;gap:8px}.card,.tile{padding:11px}
.key{gap:3px 8px}table{font-size:12px}td,th{padding:5px 1px}table b{letter-spacing:.04em}.config{gap:5px}.bar{gap:8px}.num{display:none}}
</style><main>
<header>ACTUATORSCOPE　/　P17<span>单轴仿真　·　极端案例复演</span></header>
<h1>第一拍和后续控制，哪一步改变了结果？</h1>
<p>同一初态下交换第一拍和后续控制器。每条路径都读取自己产生的反馈。选取五组中各自最大改善和最大退步，不能代表总体频率。</p>
<div class="bar"><div class="config"><select id="menu" aria-label="选择案例"></select><button id="next">下一例 →</button></div><span id="meta"></span></div>
<div id="tiles" class="grid"></div>
<section class="card"><h2>负载角轨迹 <small>　mrad</small></h2><div class="key" id="legend"></div>
<svg id="plot" role="img" aria-label="参考和四条控制轨迹"></svg>
<div class="readout"><output id="stamp"></output><input id="cursor" type="range" aria-label="回放时刻" min="1" max="200" value="17"><button id="step">下一拍</button></div>
<p class="small" id="ref"></p><table><thead><tr><th>控制路径</th><th class="num">当前角度</th><th>全程 RMS</th><th>12 拍动作编号</th></tr></thead><tbody id="paths"></tbody></table></section>
<section class="card"><h2>如何读这些差值</h2>
<p>原始控制为 GN4，联合辨识为 grid。第一项只把第 1 拍换成 grid 的动作，第二项只把第 2–12 拍交给 grid。全程替换的误差变化减去这两项得到交互项。负值表示改善。小于 0.001 mrad 的差异按零显示。</p>
<p>每条线有 200 个积分后采样点，横轴为毫秒。虚线标记首段截止。动作编号随任务和父组变化，相同编号不能跨组比较。图例可切换曲线，拖动时间条可核对每拍选择。</p></section>
<footer class="small">数据来自 P17E 自研仿真。每个案例都曾枚举七种首档并分别交给两种续策。这里只展示四条归因路径。全部数据内嵌，可离线查看。</footer>
</main><script>
const rows=__DATA__,id=x=>document.getElementById(x),menu=id('menu'),clock=id('cursor'),
 names=['参考','全程 GN4','只换第一拍','只换后续','全程 grid'],colors=['#667880','#195fa5','#bf7411','#8554ae','#007869'];
menu.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.title+'　T'+r.task+'</option>').join('');
id('legend').innerHTML=names.map((s,i)=>'<label style="color:'+colors[i]+'"><input type="checkbox" checked>'+s+'</label>').join('');
let shown=[...id('legend').querySelectorAll('input')];
function draw(){
 const d=rows[+menu.value],t=+clock.value,j=Math.floor((t-1)/17),svg=id('plot');
 id('meta').textContent='父组 '+d.parent+'　槽 '+d.slot+'　·　编号从 0 开始';
 id('tiles').innerHTML=d.delta.map((v,i)=>'<div class="tile">'+['只换第一拍','只换后续','两者交互','总变化'][i]+' · mrad<strong class="'+(i===3?'':v>0?'harm':'better')+'">'+(Math.abs(v)<.001?'0.000':(v>0?'+':'')+v.toFixed(3))+'</strong></div>').join('');
 let W=Math.max(280,Math.floor(svg.getBoundingClientRect().width)),H=W<520?238:300;
 let all=d.lines.flat(),lo=Math.floor(Math.min(...all)/50)*50,hi=Math.ceil(Math.max(...all)/50)*50;
 let x=a=>44+(a/200)*(W-62),y=a=>H-30-(a-lo)/(hi-lo)*(H-50),s='';
 svg.setAttribute('viewBox','0 0 '+W+' '+H);
 for(let k=0;k<=4;k++){
 let v=lo+(hi-lo)*k/4;
 s+='<path d="M44 '+y(v)+'H'+(W-18)+'" stroke="#e1e8e6"/><text x="37" y="'+(y(v)+4)+'" text-anchor="end">'+Math.round(v)+'</text>';
 s+='<text x="'+x(50*k)+'" y="'+(H-9)+'" text-anchor="middle">'+(k*50)+'</text>'}
 s+='<path d="M'+x(17)+' 11V'+(H-30)+'" stroke="#839498" stroke-dasharray="3 3"/>';
 for(let l of [0,2,3,1,4])if(shown[l].checked){
 let path=d.lines[l].map((v,k)=>(k?'L':'M')+x(k+1).toFixed(2)+' '+y(v).toFixed(2)).join('');
 s+='<path fill="none" stroke-width="'+(l===1||l===4?2.5:1.8)+'" stroke="'+colors[l]+'" stroke-dasharray="'+['5 5','none','6 3','3 3','none'][l]+'" d="'+path+'"/>'}
 s+='<path d="M'+x(t)+' 10V'+(H-30)+'" stroke="#193942"/>';
 d.lines.forEach((a,i)=>{if(shown[i].checked)s+='<circle r="3.5" cx="'+x(t)+'" cy="'+y(a[t-1])+'" fill="'+colors[i]+'" stroke="white"/>'});
 svg.innerHTML=s;id('stamp').textContent=t+' ms';
 id('ref').textContent='第 '+(j+1)+' 拍　·　参考角度 '+d.lines[0][t-1].toFixed(2)+' mrad　·　末拍 13 ms';
 id('paths').innerHTML=d.rms.map((v,i)=>'<tr><td style="color:'+colors[i+1]+'">'+names[i+1]+'</td><td class="num">'+d.lines[i+1][t-1].toFixed(2)+'</td><td>'+v.toFixed(3)+'</td><td><b>'+d.u[i].map((a,k)=>k===j?'<mark>'+a+'</mark>':a).join('')+'</b></td></tr>').join('')}
menu.onchange=draw;clock.oninput=draw;shown.forEach(c=>c.onchange=draw);
id('next').onclick=()=>{menu.selectedIndex=(menu.selectedIndex+1)%rows.length;draw()};
id('step').onclick=()=>{clock.value=+clock.value===200?1:Math.min(200,(Math.floor((+clock.value-1)/17)+1)*17+1);draw()};
window.addEventListener('resize',draw);draw();
</script></html>
"""


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    text=HTML.replace("__DATA__",json.dumps(records(),ensure_ascii=False,separators=(",",":")))
    if args.write:
        PAGE.write_bytes(text.encode())
    assert PAGE.read_bytes()==text.encode()
    print("PASS ten cases, forty paths and offline viewer")
