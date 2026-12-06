import json,re
from pathlib import Path
r=Path.cwd()
def slug(x):return re.sub(r'[^\w\- ]','',x.lower()).replace(' ','-')
files=[*r.glob('*.md'),r/'data/README.md',r/'presentation/ORAL_ET_QUESTIONS.md']
b=json.loads((r/'projet.ipynb').read_text());texts=[(p,p.read_text()) for p in files]+[(r/'projet.ipynb','\n'.join(''.join(c['source']) for c in b['cells'] if c['cell_type']=='markdown'))]
errors=[];count=0
for p,s in texts:
 for url in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)',s):
  if re.match(r'https?://|mailto:',url):continue
  url=url.strip('<>');path,_,anchor=url.partition('#');target=(p.parent/path).resolve() if path else p
  if not target.exists():errors.append((str(p.relative_to(r)),url,'missing'));continue
  if anchor and target.suffix=='.md':
   anchors={slug(l.lstrip('#').strip()) for l in target.read_text().splitlines() if l.startswith('#')}
   if anchor not in anchors:errors.append((str(p.relative_to(r)),url,'anchor'))
  count+=1
print('liens',count,'erreurs',errors)
(r/'results/runs/consolidation_cboe/liens.json').write_text(json.dumps({'verifies':count,'erreurs':errors},ensure_ascii=False,indent=2)+'\n')
