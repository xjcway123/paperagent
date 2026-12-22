import asyncio,csv,io,json,re,os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI,Request,HTTPException,UploadFile,File
from fastapi.responses import StreamingResponse,Response,FileResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .models import RunInput,ReviewConfirmation,LibraryAction,QuestionPolish,ContinueReview
from .settings import Settings,ROOT
from .service import RunService,TERMINAL
from .retrieval import extract_pdf

def create_app(settings=None,service=None):
    settings=settings or Settings();service=service or RunService(settings)
    @asynccontextmanager
    async def lifespan(app):
        service.store.mark_interrupted()
        yield
        await service.close()
    app=FastAPI(title='PaperAgent',version='0.3.0',lifespan=lifespan)
    app.state.service=service
    port=os.getenv('PAPERAGENT_PORT','17865')
    allowed_origins=['http://localhost:5173','http://127.0.0.1:5173',f'http://localhost:{port}',f'http://127.0.0.1:{port}']
    app.add_middleware(CORSMiddleware,allow_origins=allowed_origins,allow_methods=['GET','POST'],allow_headers=['Content-Type','X-PaperAgent','Last-Event-ID'])
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','[::1]'])
    @app.middleware('http')
    async def local_guard(request,call_next):
        if request.url.path.startswith('/api/'):
            origin=request.headers.get('origin')
            if origin and origin not in allowed_origins:return Response('Origin not allowed',status_code=403)
            if request.method=='POST' and request.headers.get('x-paperagent')!='local':return Response('Missing local request header',status_code=403)
        response=await call_next(request)
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        return response
    def get_run(rid):
        if not re.fullmatch('[a-f0-9]{32}',rid):raise HTTPException(404,'任务不存在')
        run=service.store.get(rid)
        if not run:raise HTTPException(404,'任务不存在')
        return run
    @app.get('/api/scidocs')
    def scidocs(q:str=''):
        from .scidocs import INDEX,lookup
        if not INDEX.exists():raise HTTPException(503,'SciDocs index missing')
        if len(q)>500:raise HTTPException(400,'query too long')
        return lookup(q)
    @app.get('/api/health')
    def health():return {'ok':True,'version':'0.3.0'}
    @app.get('/api/config')
    def config():return settings.public()
    @app.get('/api/runs')
    def list_runs():return service.store.list()
    @app.post('/api/runs',status_code=202)
    async def create_run(value:RunInput):
        if value.mode!='review' and value.max_papers>12:raise HTTPException(400,'此模式最多支持12篇')
        if value.mode!='review' and (value.advanced_review or value.offline_review):
            raise HTTPException(400,'增量调研和离线样例仅适用于主题综述')
        if value.offline_review:
            if value.document_ids or value.allow_full_text:
                raise HTTPException(400,'固定样例不读取上传的文件')
            value.advanced_review=True
            value.topic='离线样例 · 检索系统中的精确率、召回率与推理延迟'
        if value.runtime=='lite' and not (value.mode=='review' and value.advanced_review):
            raise HTTPException(400,'Python Runtime 仅支持高级主题综述')
        if value.advanced_review:
            value.hybrid_search=value.verify_evidence=value.library_first=True
        if value.mode in ('deepseek','slr','paper','review') and not value.offline_review and not settings.api_key:raise HTTPException(400,'请先在项目.env中配置DEEPSEEK_API_KEY，再重启服务')
        if len(service.tasks)>=8:raise HTTPException(429,'任务队列已满，请等待现有任务完成')
        for did in value.document_ids:
            if not re.fullmatch('[a-f0-9]{32}',did) or not service.store.document(did):raise HTTPException(400,'附加文档不存在')
        if value.mode in ('slr','paper'):
            from .slr import EXPECTED_SHA256
            if len(value.document_ids)!=1:raise HTTPException(400,'七步流程请上传且仅选择一份参考论文')
            doc=service.store.document(value.document_ids[0])
            if value.mode=='slr' and doc['sha256']!=EXPECTED_SHA256:raise HTTPException(400,'当前七步协议仅适用于2505.07425v1，请上传对应PDF')
            if not (settings.data/'uploads'/(doc['id']+'.pdf')).exists():raise HTTPException(400,'请重新上传PDF，以保存原文用于页码核对')
            if not value.allow_full_text:raise HTTPException(400,'七步模型抽取需授权将参考论文片段发送给DeepSeek')
            if value.mode=='slr' and set(value.sources)!={'arxiv','crossref'}:raise HTTPException(400,'此协议固定使用arXiv和Crossref，请同时选择两项来源')
        rid=service.store.create(value.model_dump());service.launch(rid)
        return {'id':rid,'status':'queued'}
    @app.get('/api/runs/{rid}/metrics')
    def run_metrics(rid:str):
        from .local_ops import metrics
        return metrics(service.store,get_run(rid))

    @app.get('/api/runs/{rid}')
    def run_detail(rid:str):return get_run(rid)
    @app.post('/api/runs/{rid}/continue',status_code=202)
    async def continue_review(rid:str,value:ContinueReview):
        run=get_run(rid)
        if (run['status'] not in ('completed','needs_review') or rid in service.tasks or
                run['input']['mode']!='review' or (run['result'] or {}).get('workflow')!='review'):
            raise HTTPException(409,'请先完成一次主题综述')
        if not run['input'].get('offline_review') and not settings.api_key:
            raise HTTPException(400,'在线调研需要配置模型服务')
        if len(service.tasks)>=8:raise HTTPException(429,'任务队列已满')
        questions=[' '.join(q.split()) for q in value.questions]
        refresh={' '.join(q.split()) for q in value.refresh}
        if (len(set(questions))!=len(questions) or any(not 5<=len(q)<=250 for q in questions)
                or not refresh.issubset(questions)):
            raise HTTPException(400,'问题须互不重复、每条 5 至 250 字，强制刷新项应在问题列表内')
        query=' '.join((value.query or '').split())
        if query and (len(query)<3 or '://' in query):
            raise HTTPException(400,'请填写至少 3 字的学术关键词，不使用网址')
        year=value.since_year if 'since_year' in value.model_fields_set else run['input'].get('since_year')
        from .review_memory import branch
        child=branch(service.store,run,questions,refresh,query,year)
        service.launch(child)
        return {'id':child,'status':'queued'}
    @app.post('/api/runs/{rid}/library',status_code=202)
    async def update_library(rid:str,value:LibraryAction):
        run=get_run(rid)
        if run['input']['mode']!='review' or run['status']!='awaiting_library' or rid in service.tasks:
            raise HTTPException(409,'任务当前未等待论文库操作')
        query=(value.query or '').strip()
        if value.query is not None and len(query)<3:raise HTTPException(400,'请填写至少3字的检索关键词')
        if query and len(run['result']['papers'])>=60:raise HTTPException(409,'此任务论文库已达到60篇上限')
        if len(service.tasks)>=8:raise HTTPException(429,'任务队列已满')
        service.store.update(rid,status='queued',error=None)
        service.launch(rid,resume=True,questions={'query':query})
        return {'id':rid,'status':'queued'}
    @app.post('/api/runs/{rid}/polish-rq')
    async def polish_rq(rid:str,value:QuestionPolish):
        run=get_run(rid)
        if run['input']['mode']!='review' or run['status']!='awaiting_rq':
            raise HTTPException(409,'只有待确认的RQ可以润色')
        if run['input'].get('offline_review'):
            return {'question':' '.join(value.question.split()).rstrip('。？！?')+'？'}
        from .topic_review import TopicReview
        from .llm import ModelError
        model=service.llm_factory(rid) if service.llm_factory else None
        pipe=TopicReview(settings,service.store,service.search,rid,model)
        try:
            question=(await pipe.ask('润色单个研究问题，保持原意和语言，不扩大范围，不回答问题。仅输出润色后的一句话。',
                                     {'topic':run['input']['topic'],'question':value.question})).strip()
        except (ModelError,ValueError):
            raise HTTPException(502,'润色暂未完成，原问题仍可手动编辑') from None
        if not 5<=len(question)<=250:raise HTTPException(502,'润色结果不符合长度要求')
        return {'question':question}
    @app.post('/api/runs/{rid}/rq/{rq}/retry',status_code=202)
    async def retry_question(rid:str,rq:str):
        run=get_run(rid)
        result=run['result'] or {}
        rows=result.get('rq_evidence',{})
        if (run['input']['mode']!='review' or run['status'] not in ('completed','needs_review')
                or rid in service.tasks):
            raise HTTPException(409,'该任务当前无法重跑RQ')
        if rq=='initialize':
            if rows or not result.get('rq_papers'):
                raise HTTPException(409,'此任务已有RQ证据或没有已确认的问题')
        elif (rows.get(rq,{}).get('status')!='failed' and
              not result.get('sections',{}).get(rq,{}).get('retryable')):
            raise HTTPException(409,'此RQ当前没有失败记录')
        if len(service.tasks)>=8:raise HTTPException(429,'任务队列已满')
        service.store.update(rid,status='queued',error=None)
        service.launch(rid,retry_rq='' if rq=='initialize' else rq)
        return {'id':rid,'status':'queued'}
    @app.post('/api/runs/{rid}/confirm-rq',status_code=202)
    async def confirm_rq(rid:str,value:ReviewConfirmation):
        run=get_run(rid)
        if run['input']['mode']!='review' or run['status']!='awaiting_rq' or rid in service.tasks:
            raise HTTPException(409,'任务当前未等待RQ确认')
        questions=[' '.join(q.split()) for q in value.questions]
        if ((not run['input'].get('library_first') and len(questions)!=run['input'].get('rq_count',3)) or len(set(questions))!=len(questions)
                or any(not 5<=len(q)<=250 for q in questions)):
            raise HTTPException(400,'请填写指定数量的不同RQ，每条5至250字')
        if len(service.tasks)>=8:raise HTTPException(429,'任务队列已满')
        service.store.update(rid,status='queued',error=None)
        service.launch(rid,resume=True,questions=questions)
        return {'id':rid,'status':'queued'}
    @app.post('/api/runs/{rid}/cancel')
    async def cancel(rid:str):
        run=get_run(rid)
        if run['status'] in TERMINAL:return {'status':run['status']}
        service.cancel(rid);return {'status':'cancelling'}
    @app.post('/api/runs/{rid}/resume',status_code=202)
    async def resume(rid:str):
        run=get_run(rid)
        if rid in service.tasks:raise HTTPException(409,'任务仍在运行')
        if run['status'] not in ('failed','cancelled','interrupted'):raise HTTPException(409,'该任务无需恢复')
        if len(service.tasks)>=8:raise HTTPException(429,'任务队列已满')
        service.store.update(rid,status='queued',error=None);service.store.event(rid,'queued','status','从最近检查点恢复')
        service.launch(rid,resume=True);return {'id':rid,'status':'queued'}
    @app.get('/api/runs/{rid}/events')
    async def event_stream(rid:str,request:Request,after:int=0):
        get_run(rid)
        try:cursor=max(after,int(request.headers.get('last-event-id','0')))
        except ValueError:raise HTTPException(400,'无效事件游标')
        async def stream():
            nonlocal cursor
            while not await request.is_disconnected():
                events=service.store.events(rid,cursor)
                for event in events:
                    cursor=event['id'];yield f"id: {cursor}\nevent: update\ndata: {json.dumps(event,ensure_ascii=False)}\n\n"
                run=service.store.get(rid)
                if run['status'] in TERMINAL and not events:
                    yield 'event: done\ndata: {}\n\n';break
                yield ': heartbeat\n\n';await asyncio.sleep(.7)
        return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-cache','X-Accel-Buffering':'no'})
    @app.post('/api/documents',status_code=201)
    async def upload(file:UploadFile=File(...)):
        blob=await file.read(20*1024*1024+1)
        if len(blob)>20*1024*1024:raise HTTPException(413,'PDF不能超过20MB')
        try:pages,chunks=await asyncio.to_thread(extract_pdf,blob)
        except Exception as exc:
            message=str(exc) if isinstance(exc,ValueError) else 'PDF解析失败，请上传文本型PDF'
            raise HTTPException(400,message) from None
        name=Path((file.filename or 'document.pdf').replace('\\','/')).name[:120]
        doc=service.store.add_document(name,pages,chunks,blob)
        folder=settings.data/'uploads';folder.mkdir(parents=True,exist_ok=True)
        await asyncio.to_thread((folder/(doc['id']+'.pdf')).write_bytes,blob)
        from .slr import EXPECTED_SHA256
        return {**doc,'slr_compatible':service.store.document(doc['id'])['sha256']==EXPECTED_SHA256}
    @app.get('/api/documents/{did}/pdf')
    def original_pdf(did:str):
        if not re.fullmatch('[a-f0-9]{32}',did) or not service.store.document(did):raise HTTPException(404,'文档不存在')
        path=settings.data/'uploads'/(did+'.pdf')
        if not path.exists():raise HTTPException(404,'原文未保留，请重新上传')
        return FileResponse(path,media_type='application/pdf',headers={'Content-Disposition':'inline; filename="reference.pdf"'})
    @app.get('/api/runs/{rid}/extractions')
    def partial_extractions(rid:str):
        run=get_run(rid)
        if run['input']['mode'] not in ('slr','paper'):return []
        folder=settings.data/'slr_runs'/rid
        rows=[]
        for path in sorted(folder.glob('model_*.json')):
            if re.fullmatch(r'model_(REF|P\d+)\.json',path.name):
                try:rows.append(json.loads(path.read_text(encoding='utf8')))
                except (OSError,ValueError):pass
        return rows
    @app.get('/api/runs/{rid}/protocol')
    def generated_protocol(rid:str):
        run=get_run(rid)
        if run['result'] and run['result'].get('protocol'):return run['result']['protocol']
        path=settings.data/'slr_runs'/rid/'protocol.json'
        if not path.exists():return None
        try:return json.loads(path.read_text(encoding='utf8'))
        except (OSError,ValueError):return None
    @app.get('/api/runs/{rid}/export/{kind}')
    def export(rid:str,kind:str):
        run=get_run(rid);result=run['result']
        if not result or result.get('workflow') in ('review_draft','review_library'):raise HTTPException(409,'报告尚未生成')
        bibliography=result.get('papers',[])
        if 'cited_paper_ids' in result:
            bibliography=[p for p in bibliography if p['id'] in result['cited_paper_ids']]
        if kind=='markdown':content=result['report_markdown'];ext='md';media='text/markdown'
        elif kind=='json':content=json.dumps(run,ensure_ascii=False,indent=2);ext='json';media='application/json'
        elif kind=='bibtex':
            def esc(s):return str(s).replace('\\','\\textbackslash{}').replace('{','\\{').replace('}','\\}').replace('\n',' ')
            content='\n\n'.join('@misc{'+p['id']+',\n  title={'+esc(p['title'])+'},\n  author={'+esc(' and '.join(p['authors']))+'},\n  year={'+str(p['year'] or '')+'},\n  url={'+esc(p['url'])+'},\n  note={verification: '+esc(p['verification'])+'; scope: metadata/abstract}\n}' for p in bibliography)
            ext='bib';media='text/plain'
        elif kind=='ris':
            def one(p):
                clean=lambda s:str(s).replace('\n',' ').replace('\r',' ')
                fields=['TY  - GEN','TI  - '+clean(p['title'])]+['AU  - '+clean(a) for a in p['authors']]
                fields+=['PY  - '+str(p['year'] or ''),'UR  - '+clean(p['url']),'N1  - '+p['verification']]
                if p.get('doi'):fields.append('DO  - '+clean(p['doi']))
                return '\n'.join(fields+['ER  - ',''])
            content='\n'.join(one(p) for p in bibliography);ext='ris';media='text/plain'
        else:raise HTTPException(404,'不支持该导出格式')
        return Response(content,media_type=media,headers={'Content-Disposition':f'attachment; filename="paperagent-{rid[:8]}.{ext}"'})
    dist=ROOT/'frontend/dist'
    if dist.exists():
        from fastapi.staticfiles import StaticFiles
        app.mount('/assets',StaticFiles(directory=dist/'assets'),name='assets')
        @app.get('/')
        def index():return FileResponse(dist/'index.html')
    return app

app=create_app()

