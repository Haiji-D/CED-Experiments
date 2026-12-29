"""Validate the finished Markdown and make the referenced sources and readings portable."""
from pathlib import Path
from urllib.parse import unquote,quote
from zipfile import ZipFile, ZIP_DEFLATED
from base64 import b64encode
from PIL import Image
from markdown_it import MarkdownIt
import re,os
root=Path.cwd()
doc=Path(os.environ['REPORT_MD'])
out=Path(os.environ['REPORT_TABLE'])
source=doc.read_text()
md=MarkdownIt('commonmark',{'html':True}).enable('table')
body=md.render(source)
assert body.count('<table>')==35 and body.count('<img ')==13
assert '**' not in body
assets={doc}
for block in re.split(r'\n\s*\n',source):
    if block.startswith('|'):
        assert len(set(row.count('|') for row in block.splitlines()))==1,block[:120]

def build(where):
    def replace(m):
        kind,ref=m.groups()
        if ref.startswith('#'):
            assert f'id="{ref[1:]}"' in body
            return m.group()
        path,sep,fragment=unquote(ref).partition('#')
        target=(doc.parent/path).resolve().relative_to(root)
        assert target.is_file() and target.stat().st_size>0,target
        assert target.suffix in ('.py','.sh','.csv','.md','.png','.json','.jsonl')
        assets.add(target)
        if kind=='src':
            with Image.open(target) as img:
                img.verify()
            uri='data:image/png;base64,'+b64encode(target.read_bytes()).decode()
        else:
            uri=quote(os.path.relpath(target,where))+sep+fragment
        return kind+'="'+uri+'"'
    content=re.sub(r'(src|href)="([^"]+)"',replace,body)
    content=content.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CED 四维可解释性实验报告</title>
<style>
body{background:#f2f6f8;color:#1b3548;font-family:system-ui,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.83;margin:0}
main{max-width:1050px;margin:auto;padding:32px clamp(16px,4vw,62px) 5em;background:white;border-top:6px solid #007d75}
h1,h2,h3{line-height:1.4;color:#142c48}h1{font-size:2em}h2{margin-top:2.35em;border-top:2px solid #137c79;padding-top:1em}h3{margin-top:2em;color:#075e64}
a{color:#145891;text-underline-offset:3px;text-decoration-thickness:1px}strong{color:#133757}em{color:#50677c;font-style:normal;font-size:.93em}
img{display:block;max-width:100%;height:auto;margin:1.8em auto 0}table{border-collapse:collapse;min-width:100%;font-size:.91em;line-height:1.57;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto;margin:1.35em 0}th,td{padding:.63em .82em;border-bottom:1px solid #dae4ea;min-width:4.5em}
th{background:#193956;color:white}tr:nth-child(even){background:#f0f6f8}td:first-child{font-weight:550}code{background:#edf3f7;border-radius:4px;padding:.1em .3em;overflow-wrap:anywhere}p,li{overflow-wrap:anywhere}
@media print{body{font-size:10pt}main{padding:0}h1,h2,h3{break-after:avoid}tr,img{break-inside:avoid}.scroll{overflow:visible}img{max-height:65vh;object-fit:contain}}
</style><main>"""+content+"</main></html>"

web=build(out)
view=build(root)
(out/'CED-16k.html').write_text(web)
archive=out/'CED-16k.zip'
assets.add(Path('src/report/package.py'))
with ZipFile(archive.with_suffix('.tmp'),'w',compression=ZIP_DEFLATED) as pack:
    pack.writestr('CED-16k.html',view)
    for p in sorted(assets):
        pack.write(p,p.as_posix())
with ZipFile(archive.with_suffix('.tmp')) as pack:
    assert pack.testzip() is None
    assert all(str(p) in pack.namelist() for p in assets)
archive.with_suffix('.tmp').replace(archive)
print('Verified all links, 13 figures, 35 tables and',len(assets)+1,'ZIP entries.')
