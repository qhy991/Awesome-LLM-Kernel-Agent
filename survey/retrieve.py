"""Retrieve bounded search snapshots. Run in an empty directory to refresh."""
import requests, time, csv, json, re, datetime as dt, os
from pathlib import Path
from xml.etree import ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
arx=[
'(ti:kernel OR ti:kernels OR ti:CUDA OR ti:Triton OR ti:GPU) AND (ti:LLM OR ti:LLMs OR ti:"language models" OR ti:"language model" OR ti:agent OR ti:agents OR ti:agentic)',
'(ti:"kernel generation" OR ti:"kernel optimization" OR ti:"kernel synthesis" OR ti:"GPU programming" OR ti:"CUDA generation" OR ti:"GPU code") AND (abs:LLM OR abs:LLMs OR abs:"language models" OR abs:"language model" OR abs:agentic)',
'(abs:KernelBench OR abs:TritonBench OR abs:"GPU kernel generation" OR abs:"CUDA kernel generation")',
'(ti:"accelerator optimization" OR ti:"inference optimization" OR ti:"serving optimization" OR ti:"GPU code generation" OR ti:"kernel agents" OR ti:"GPU programming" OR ti:"Triton code" OR ti:"GPU optimization") AND (abs:agentic OR abs:agents OR abs:"large language model" OR abs:LLMs)']
phrases=['LLM GPU kernel generation','GPU kernel optimization language models','CUDA code generation large language models','Triton kernel generation','kernelbench']
def get(db):
 rows=[]; info=[]
 for n,q in enumerate({'arXiv':arx,'Crossref':phrases,'HF':phrases,'OpenReview':['KernelBench','TritonBench','GPU kernel generation','CUDA kernel generation','kernel optimization']}[db],1):
  ident=db+str(n)
  if db=='arXiv':
   url='https://export.arxiv.org/api/query';params={'search_query':q+' AND submittedDate:[202001010000 TO 202612162359]','start':0,'max_results':750,'sortBy':'submittedDate','sortOrder':'ascending'}
  elif db=='Crossref':
   url='https://api.crossref.org/works';params={'query.title':q,'rows':100,'filter':'from-pub-date:2020-01-01,until-pub-date:2026-12-16','select':'DOI,title,issued,author,abstract,URL,type'}
  elif db=='HF':
   url='https://huggingface.co/api/papers/search';params={'q':q,'limit':100}
  else:
   url='https://api2.openreview.net/notes/search';params={'term':q,'content':'all','limit':100,'offset':0}
  p=Path('raw')/(ident+'.raw');p.parent.mkdir(exist_ok=True)
  def add(uid,title,uri,year,abstract):
   rows.append([ident,uid,' '.join(title.split()),uri,str(year)[:4],' '.join(re.sub('<[^>]*>',' ',abstract or '').split())])
  total='';status='retrieved';init=len(rows)
  try:
   if not p.exists():
    for attempt in range(3):
     time.sleep(3.5 if db=='arXiv' else 1.1)
     r=requests.get(url,params=params,timeout=45)
     if r.status_code==200:break
     if r.status_code not in (429,502,503,504):break
     time.sleep(5+4*attempt)
    r.raise_for_status()
    p.write_bytes(r.content)
   if db=='arXiv':
    root=ET.fromstring(p.read_bytes())
    total=root.findtext('{*}totalResults')
    for z in root.findall('{*}entry'):
     urlp=z.findtext('{*}id').replace('http:','https:')
     if '/abs/' not in urlp:raise ValueError(z.findtext('{*}summary'))
     add('arXiv:'+re.sub('v[0-9]+$','',urlp.split('/')[-1]),z.findtext('{*}title'),urlp,z.findtext('{*}published'),z.findtext('{*}summary'))
   elif db=='Crossref':
    doc=json.loads(p.read_bytes())['message'];total=doc['total-results']
    for z in doc['items']:add('doi:'+z['DOI'].lower(),(z.get('title') or [''])[0],z['URL'],z['issued']['date-parts'][0][0],z.get('abstract'))
   elif db=='HF':
    for t in json.loads(p.read_bytes()):
     z=t['paper'];add('arXiv:'+z['id'],z['title'],'https://arxiv.org/abs/'+z['id'],z['publishedAt'],z.get('summary',''))
   else:
    doc=json.loads(p.read_bytes());total=doc.get('count','')
    for z in doc['notes']:
     def val(key):
      t=z['content'].get(key,''); return t.get('value','') if isinstance(t,dict) else t
     add('or:'+z['forum'],val('title'),'https://openreview.net/forum?id='+z['forum'],dt.datetime.fromtimestamp(z['cdate']/1000,dt.timezone.utc).year,val('abstract'))
  except Exception as exc:
   status='ERROR '+str(exc)[:125]
  print(ident,len(rows)-init,total,status,flush=True)
  info.append([ident,requests.Request('GET',url,params=params).prepare().url,total,len(rows)-init,status])
  for file,heads,data in [(db,['query','uid','title','url','year','abstract'],rows),(db+'-queries',['query','request','reported_total','retrieved','status'],info)]:
   with open(file+'.tsv','w',newline='') as out:
    w=csv.writer(out,delimiter='\t');w.writerow(heads);w.writerows(data)
if __name__=='__main__':
 with ThreadPoolExecutor(4) as ex:list(ex.map(get,['arXiv','Crossref','HF','OpenReview']))
