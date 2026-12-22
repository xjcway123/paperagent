import asyncio, hashlib, html, json, re, time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
import httpx
from .models import Paper

def plain(value):return html.unescape(re.sub(r'<[^>]+>',' ',value or '')).strip()
def norm_title(value):return re.sub(r'\W+','',value.lower())
def arxiv_id(value):return re.sub(r'v\d+$','',value.rsplit('/',1)[-1])
def identity(p):
    keys=set()
    if p.doi:keys.add('doi:'+p.doi.lower().strip())
    if p.arxiv_id:keys.add('arxiv:'+arxiv_id(p.arxiv_id))
    if p.doi and p.doi.lower().startswith('10.48550/arxiv.'):
        keys.add('arxiv:'+arxiv_id(p.doi.lower().split('arxiv.',1)[1]))
    return keys

def deduplicate(records,limit):
    out=[]
    for raw in records:
        paper=Paper.model_validate(raw);keys=identity(paper)
        old=next((p for p in out if keys and keys & identity(p)),None)
        if old:
            if norm_title(old.title)!=norm_title(paper.title):old.conflicts.append('strong_identifier_title_conflict')
            old.sources=list(dict.fromkeys(old.sources+paper.sources))
            old.source_records+=paper.source_records
            if not old.abstract:old.abstract=paper.abstract
            if not old.doi:old.doi=paper.doi
            if not old.arxiv_id:old.arxiv_id=paper.arxiv_id
        else:
            if any(norm_title(p.title)==norm_title(paper.title) for p in out):paper.conflicts.append('same_title_without_matching_identifier')
            out.append(paper)
    out=out[:limit]
    for index,paper in enumerate(out,1):paper.id='P'+str(index)
    return [p.model_dump() for p in out]

def parse_arxiv(text):
    root=ET.fromstring(text);ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'};out=[]
    for e in root.findall('a:entry',ns):
        raw=e.findtext('a:id','',ns)
        if '/abs/' not in raw:continue
        aid=arxiv_id(raw);published=e.findtext('a:published','',ns)
        out.append(Paper(title=' '.join(e.findtext('a:title','',ns).split()),authors=[a.findtext('a:name','',ns) for a in e.findall('a:author',ns)],
                         year=int(published[:4]) if published[:4].isdigit() else None,abstract=' '.join(e.findtext('a:summary','',ns).split()),
                         arxiv_id=aid,doi=e.findtext('x:doi',None,ns),url='https://arxiv.org/abs/'+aid,source='arxiv',sources=['arxiv'],
                         publication_type='preprint',source_records=[{'source':'arxiv','identifier':aid,'retrieved_at':datetime.now(timezone.utc).isoformat()}]).model_dump())
    return out

def parse_crossref(items):
    out=[]
    for r in items:
        if not r.get('title') or not r.get('DOI'):continue
        date=(r.get('published') or r.get('issued') or {}).get('date-parts',[[None]])
        out.append(Paper(title=plain(r['title'][0]),authors=[(' '.join([a.get('given',''),a.get('family','')])).strip() for a in r.get('author',[])][:20],
                         year=date[0][0],abstract=plain(r.get('abstract','')),doi=r['DOI'],url='https://doi.org/'+r['DOI'],source='crossref',sources=['crossref'],
                         publication_type=r.get('type','unknown'),source_records=[{'source':'crossref','identifier':r['DOI'],'retrieved_at':datetime.now(timezone.utc).isoformat()}]).model_dump())
    return out

class AcademicSearch:
    def __init__(self,store,transport=None):
        self.store=store;self.transport=transport;self.lock=asyncio.Lock();self.last_arxiv=0
    async def request(self,client,url,attempt,params):
        try:
            return await client.get(url,params=params)
        except (httpx.TimeoutException,httpx.NetworkError):
            if attempt:
                raise
            await asyncio.sleep(.5)
            return None
    async def fetch(self,source,query,limit):
        key=hashlib.sha256(json.dumps([source,query,limit]).encode()).hexdigest()
        cached=self.store.cached(key)
        if cached is not None:return cached,True
        headers={'User-Agent':'PaperAgent/0.1 (local research prototype; metadata queries only)'}
        async with httpx.AsyncClient(timeout=35,follow_redirects=True,transport=self.transport,headers=headers) as client:
            for attempt in range(2):
                if source not in ('arxiv','crossref'):
                    raise ValueError('unsupported source')
                if source=='arxiv':
                    async with self.lock:
                        await asyncio.sleep(max(0,3.1-(time.monotonic()-self.last_arxiv)))
                        self.last_arxiv=time.monotonic()
                        response=await self.request(client,'https://export.arxiv.org/api/query',attempt,params={'search_query':'all:'+query,'start':0,'max_results':limit,'sortBy':'relevance'})
                else:
                    response=await self.request(client,'https://api.crossref.org/works',attempt,params={'query.bibliographic':query,'rows':limit})
                if response is None:continue
                if response.status_code in (429,500,502,503,504) and attempt==0:
                    await asyncio.sleep(3);continue
                response.raise_for_status();break
        records=parse_arxiv(response.text) if source=='arxiv' else parse_crossref(response.json()['message']['items'])
        self.store.cache(key,records);return records,False
    async def search(self,query,sources,limit):
        async def one(source):
            try:
                records,cached=await self.fetch(source,query,limit)
                return records,{'source':source,'query':query,'status':'succeeded','rows':len(records),'cached':cached}
            except (httpx.HTTPError,ValueError,ET.ParseError,KeyError) as exc:
                return [],{'source':source,'query':query,'status':'failed','error':type(exc).__name__}
        results=await asyncio.gather(*(one(s) for s in dict.fromkeys(sources)))
        return [p for rs,_ in results for p in rs],[status for _,status in results]
    async def verify(self,paper):
        expected=Paper.model_validate(paper)
        try:
            async with httpx.AsyncClient(timeout=25,follow_redirects=True,transport=self.transport,headers={'User-Agent':'PaperAgent/0.1'}) as client:
                if expected.arxiv_id:
                    async with self.lock:
                        await asyncio.sleep(max(0,3.1-(time.monotonic()-self.last_arxiv)));self.last_arxiv=time.monotonic()
                        r=await client.get('https://export.arxiv.org/api/query',params={'id_list':expected.arxiv_id})
                    r.raise_for_status();records=parse_arxiv(r.text)
                elif expected.doi:
                    from urllib.parse import quote
                    r=await client.get('https://api.crossref.org/works/'+quote(expected.doi,safe=''))
                    r.raise_for_status();records=parse_crossref([r.json()['message']])
                else:return 'manual_needed'
            if not records:return 'not_found'
            actual=Paper.model_validate(records[0])
            same_title=norm_title(expected.title)==norm_title(actual.title)
            same_year=expected.year is None or actual.year==expected.year
            first_author=not expected.authors or not actual.authors or norm_title(expected.authors[0])==norm_title(actual.authors[0])
            same_identifier=bool(identity(expected) & identity(actual))
            return 'verified' if same_title and same_year and first_author and same_identifier else 'mismatch'
        except (httpx.HTTPError,ValueError,ET.ParseError,KeyError):return 'manual_needed'

DEMO_PAPERS=[
 {'title':'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks','authors':['Patrick Lewis','Ethan Perez','Aleksandra Piktus'],'year':2020,'arxiv_id':'2005.11401','url':'https://arxiv.org/abs/2005.11401','abstract':'演示用人工概述：研究将参数化生成模型与外部文档检索结合，用于知识密集型自然语言任务。此处不提供论文全文、实验指标或效果结论。'},
 {'title':'ReAct: Synergizing Reasoning and Acting in Language Models','authors':['Shunyu Yao','Jeffrey Zhao','Dian Yu'],'year':2022,'arxiv_id':'2210.03629','url':'https://arxiv.org/abs/2210.03629','abstract':'演示用人工概述：研究交替使用推理和动作与外部环境交互。此处仅用于展示论文卡片及引用关联，不代表实时检索或全文阅读。'},
 {'title':'Attention Is All You Need','authors':['Ashish Vaswani','Noam Shazeer','Niki Parmar'],'year':2017,'arxiv_id':'1706.03762','url':'https://arxiv.org/abs/1706.03762','abstract':'演示用人工概述：提出以注意力机制为核心的Transformer架构。此处未提供完整方法或实验结果，不能据此撰写正式文献综述。'}]

def demo_papers(limit):
    return deduplicate([Paper(**p,source='demo_fixture',sources=['demo_fixture'],publication_type='preprint',verification='demo_not_verified').model_dump() for p in DEMO_PAPERS],limit)
