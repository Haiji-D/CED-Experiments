"""Package the short report as one portable file, including all figure bytes."""
from base64 import b64encode
from html import escape
from pathlib import Path
from urllib.parse import unquote
import os
import re

from markdown_it import MarkdownIt
from PIL import Image

doc = Path(os.environ['BRIEF_MD'])
out = Path(os.environ['BRIEF_HTML'])
md = MarkdownIt()
source = doc.read_text()
parts = re.split(r'<a id="\w+"></a>\s+## ', source)
assert len(parts) == 7
slides = []

def page(area, title, content):
    slides.append((area, title, content))

def embed(match):
    path = doc.parent / unquote(match[1])
    with Image.open(path) as pic:
        pic.verify()
    return 'src="data:image/png;base64,' + b64encode(path.read_bytes()).decode() + '"'

intro = parts[0].strip().split('\n\n')
page('实验设置', 'CED 四维实验', md.render('\n\n'.join(intro[2:])))
for part in parts[1:-1]:
    heading, *items = part.split('### ')
    area = heading.strip().split('　', 1)[1].split(' · ')[0]
    for item in items:
        title, text = item.strip().split('\n', 1)
        body = re.sub(r'src="([^"]+)"', embed, md.render(text))
        assert body.count('<img ')==1 and body.count('<p>')==2
        page(area, title, body)
assert len(slides)==20
end = parts[-1].strip().split('\n\n')[1:]
assert len(end)==6
page('结果分析与结论', '四个维度的观察', md.render('\n\n'.join(end[:4])))
page('结果分析与结论', '证据边界与综合结论', md.render('\n\n'.join(end[4:])))
sections, options = [], []
for i, (area, title, content) in enumerate(slides,1):
    sections.append(f'<section id="p{i}"><div class="tag">{i:02d}　/　{escape(area)}</div><h1>{escape(title)}</h1>{content}</section>')
    options.append(f'<option value="{i}">{i:02d}　{escape(title)}</option>')
html='''<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CED 四维实验 · 离线展示</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#eff4f7;color:#18334c;font-family:system-ui,"PingFang SC","Microsoft Yahei",sans-serif}
header{background:#142d48;color:white;display:flex;align-items:center;padding:.6rem 3.5vw;gap:.7rem;position:sticky;top:0;z-index:2}
b{letter-spacing:.12em;margin-right:1em}
select,button{font:inherit;color:white;border:1px solid #7c93aa;border-radius:6px;background:#1b3b5a;padding:.4rem .65rem;cursor:pointer}
select{max-width:min(50vw,34rem);flex:1;min-width:4rem}
button:disabled{opacity:.45;cursor:default}
output{margin-left:auto;font-variant-numeric:tabular-nums;white-space:nowrap}
main{max-width:1230px;margin:auto}
section{background:white;padding:clamp(16px,3.4vh,44px) 5% 1.4rem;border-top:4px solid #04837a;min-height:calc(100vh - 62px);margin-bottom:1rem}
section:last-child,.active section{margin-bottom:0}
.tag{font-size:.91rem;letter-spacing:.04em;color:#00746a;font-weight:650}
h1{font-size:clamp(1.25rem,3vh,2.1rem);line-height:1.4;margin:.5rem 0 .65rem}
p{line-height:1.73;font-size:clamp(1rem,2vh,1.24rem);margin:.45rem 0 1rem}
p:has(img){margin-bottom:0}
img{width:100%;max-height:calc(100vh - 309px);min-height:260px;object-fit:contain;display:block;margin:auto;cursor:zoom-in}
strong{color:#016e67}
section:first-child,section:last-child{padding-top:12vh}
section:first-child h1,section:last-child h1{font-size:clamp(1.9rem,4vw,3.1rem);margin-bottom:2rem}
section:first-child p,section:last-child p{line-height:1.9;max-width:43em;font-size:clamp(1.1rem,1.6vw,1.45rem)}
dialog{max-width:99vw;max-height:98vh;background:white;border:0;padding:0;cursor:zoom-out}
dialog::backdrop{background:#102439de}
dialog img{width:auto;max-width:98vw;max-height:97vh;min-height:0;cursor:zoom-out}
@media(max-width:720px){header{gap:.35rem;padding:.48rem}b{display:none}button,select{padding:.35rem;font-size:.85rem}output{font-size:.8rem}img{min-height:0;max-height:none}section:first-child,section:last-child{padding-top:6vh}}
@media print{@page{size:A4 landscape;margin:9mm}body{background:white}header,dialog{display:none}main{max-width:none}section,section[hidden]{display:block!important;break-after:page;min-height:0;margin:0;padding:4mm}section:last-child{break-after:auto}p{font-size:11pt;line-height:1.5}h1{font-size:16pt}img{height:auto;max-height:130mm;min-height:0}}
</style></head><body>
<header><b>CED</b><select aria-label="跳到实验">OPTIONS</select>
<output aria-live="polite"></output><button id="prev">上一页</button><button id="next">下一页</button></header>
<main>SLIDES</main><dialog aria-label="放大结果图"></dialog>
<script>
const list=Array.from(document.querySelectorAll('main section'));
const picker=document.querySelector('select'), modal=document.querySelector('dialog');
const prev=document.getElementById('prev'),next=document.getElementById('next');
let index=1;
function show(){
  const n=Number(location.hash.slice(2));
  index=Number.isInteger(n)&&n>0&&n<=list.length?n:1;
  list.forEach((s,i)=>s.hidden=i+1!==index);
  prev.disabled=index===1;next.disabled=index===list.length;
  picker.value=String(index);document.querySelector('output').textContent=index+' / '+list.length;
  window.scrollTo(0,0);
}
function jump(n){if(n>=1&&n<=list.length){location.hash='p'+n}}
picker.onchange=()=>jump(Number(picker.value));
prev.onclick=()=>jump(index-1);next.onclick=()=>jump(index+1);
document.onkeydown=e=>{
 if(modal.open||e.target===picker)return;
 if(e.key==='ArrowLeft')jump(index-1);
 if(e.key==='ArrowRight')jump(index+1);
};
document.querySelectorAll('main img').forEach(img=>img.onclick=()=>{
 modal.replaceChildren(img.cloneNode());modal.showModal();
});
modal.onclick=()=>modal.close();
document.body.classList.add('active');
window.onhashchange=show;show();
</script></body></html>'''.replace('OPTIONS',''.join(options)).replace('SLIDES','\n'.join(sections))
assert html.count('data:image/png;base64,')==19
out.write_text(html)
print('Saved',out,len(sections),'pages')
