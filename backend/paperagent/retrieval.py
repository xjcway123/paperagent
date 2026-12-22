import re,math
from collections import Counter
from io import BytesIO
from urllib.parse import urlsplit
import httpx
from pypdf import PdfReader

def tokens(text):
    words=re.findall(r'[a-z0-9]+',text.lower());cjk=re.findall(r'[\u4e00-\u9fff]',text)
    return words+cjk+[''.join(cjk[i:i+2]) for i in range(len(cjk)-1)]

def extract_pdf(blob):
    if not blob.lstrip().startswith(b'%PDF'):raise ValueError('仅接受PDF文件')
    reader=PdfReader(BytesIO(blob))
    if reader.is_encrypted:raise ValueError('请上传未加密的PDF')
    if len(reader.pages)>100:raise ValueError('第一版最多支持100页PDF')
    chunks=[];size=0
    for page_num,page in enumerate(reader.pages,1):
        text=page.extract_text() or '';size+=len(text)
        if size>500000:raise ValueError('PDF文本超出50万字符限制')
        heading=''
        for line in text.splitlines():
            if re.match(r'^\s*\d+(?:\.\d+)*\s+\S',line) and len(line)<120:heading=line.strip();break
        for offset in range(0,len(text),1050):
            value=text[offset:offset+1200].strip()
            if value:chunks.append({'page':page_num,'heading':heading,'text':value})
    if not chunks:raise ValueError('未提取到文本；扫描件需要先做OCR，第一版不会自动OCR')
    return len(reader.pages),chunks

def retrieve(query,chunks,k=6):
    """BM25-style lexical retrieval. No claim of semantic embeddings."""
    if not chunks:return []
    docs=[Counter(tokens(c['text'])) for c in chunks];n=len(docs)
    avg=sum(sum(d.values()) for d in docs)/max(n,1);q=set(tokens(query))
    scores=[]
    for i,doc in enumerate(docs):
        score=0
        for term in q:
            df=sum(term in d for d in docs);freq=doc.get(term,0)
            if freq:
                idf=math.log(1+(n-df+0.5)/(df+0.5));length=sum(doc.values())
                score+=idf*freq*2.5/(freq+1.5*(0.25+0.75*length/max(avg,1)))
        scores.append((score,i))
    return [dict(chunks[i],score=round(score,5)) for score,i in sorted(scores,reverse=True)[:k] if score>0]


def retrieval_variant(settings):
    if not getattr(settings, 'milvus_rank_url', ''):
        return 'lexical'
    return 'milvus-rq-v1' if getattr(settings, 'milvus_policy', '') == 'always' else 'milvus-on-gap-v1'


async def rank_fulltext(pipe, query, chunks, k, *, supplement=False):
    """Rank already approved PDF fragments; retain the original text and page metadata."""
    settings = getattr(pipe, 'settings', None)
    endpoint = getattr(settings, 'milvus_rank_url', '')
    if not supplement and retrieval_variant(settings) != 'milvus-rq-v1':
        return retrieve(query, chunks, k), 'lexical'
    if not endpoint or not chunks:
        return retrieve(query, chunks, k), 'lexical'
    address = urlsplit(endpoint)
    if (address.scheme != 'http' or address.hostname not in {'127.0.0.1', 'localhost', '::1'}
            or address.username or address.password or address.path not in {'', '/'} or address.query):
        return retrieve(query, chunks, k), 'lexical_fallback'
    try:
        async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
            response = await client.post(endpoint.rstrip('/') + '/rank',
                json={'query': query[:2500], 'texts': [c['text'] for c in chunks[:400]], 'limit': k})
            response.raise_for_status()
            result = response.json()
        if result.get('engine') != 'milvus' or not isinstance(result.get('hits'), list):
            raise ValueError('invalid ranking')
        hits = []
        seen = set()
        for item in result['hits']:
            index = item['index']
            if type(index) is not int or not 0 <= index < min(400, len(chunks)) or index in seen:
                raise ValueError('invalid ranking index')
            seen.add(index)
            hits.append({**chunks[index], 'score': float(item['score'])})
        if not hits:
            raise ValueError('empty ranking')
        return hits[:k], 'milvus'
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        return retrieve(query, chunks, k), 'lexical_fallback'
