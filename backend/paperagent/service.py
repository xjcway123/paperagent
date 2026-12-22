import asyncio
from contextlib import asynccontextmanager, suppress
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command
from .store import Store
from .sources import AcademicSearch
from .workflow import Pipeline

TERMINAL={'completed','needs_review','failed','cancelled','interrupted','awaiting_rq','awaiting_library'}

@asynccontextmanager
async def active_budget(store, rid, settings):
    """Count only execution slices, excluding queue and LangGraph human interrupts."""
    run = store.get(rid)
    req = run['input']
    if req.get('mode') != 'review' or not req.get('advanced_review') or req.get('offline_review'):
        yield
        return
    used = run['usage'].get('active_ms', 0)
    remaining = settings.review_max_seconds - used / 1000
    if remaining <= 0:
        raise ValueError('REVIEW_TIME_BUDGET_EXCEEDED')
    loop = asyncio.get_running_loop()
    start = loop.time()
    def flush():
        store.set_active_ms(rid, used + round((loop.time() - start) * 1000))
    async def heartbeat():
        while True:
            await asyncio.sleep(2)
            flush()
    pulse = asyncio.create_task(heartbeat())
    deadline = asyncio.timeout(remaining)
    try:
        async with deadline:
            yield
    except TimeoutError:
        if not deadline.expired():
            raise
        # Windows can schedule timeout callbacks one clock tick early.
        # Once our deadline fires, do not grant a fresh slice on resume.
        store.set_active_ms(rid, round(settings.review_max_seconds*1000))
        raise ValueError('REVIEW_TIME_BUDGET_EXCEEDED') from None
    finally:
        pulse.cancel()
        with suppress(asyncio.CancelledError):
            await pulse
        flush()

class RunService:
    def __init__(self,settings,search=None,llm_factory=None):
        self.settings=settings;self.store=Store(settings.data)
        self.search=search or AcademicSearch(self.store);self.llm_factory=llm_factory
        self.tasks={};self.slots=asyncio.Semaphore(settings.max_active)
    def launch(self,rid,resume=False,questions=None,retry_rq=None):
        task=asyncio.create_task(self.execute(rid,resume,questions,retry_rq));self.tasks[rid]=task
        task.add_done_callback(lambda _task:self.tasks.pop(rid,None))
    async def execute(self,rid,resume=False,questions=None,retry_rq=None):
        store=self.store;run=store.get(rid)
        try:
            async with self.slots, active_budget(store,rid,self.settings):
                store.update(rid,status='running',error=None)
                if run['input']['mode'] in ('slr','paper'):
                    from .web_slr import WebSLR
                    from pypdf import PdfReader
                    if run['input']['mode']=='paper':
                        from .paper_flow import PaperFlow
                        factory=PaperFlow
                    else:factory=WebSLR
                    pipe=factory(self.settings,store,self.search,rid,self.llm_factory(rid) if self.llm_factory else None)
                    pipe.pages=await asyncio.to_thread(lambda:[p.extract_text() or '' for p in PdfReader(pipe.pdf).pages])
                elif run['input']['mode']=='review':
                    if run['input'].get('advanced_review'):
                        from .advanced_review import AdvancedReview
                        pipe=AdvancedReview(self.settings,store,self.search,rid,
                            self.llm_factory(rid) if self.llm_factory and not run['input'].get('offline_review') else None)
                    else:
                        from .topic_review import TopicReview
                        pipe=TopicReview(self.settings,store,self.search,rid,self.llm_factory(rid) if self.llm_factory else None)
                else:
                    pipe=Pipeline(self.settings,store,self.search,rid,self.llm_factory(rid) if self.llm_factory else None)
                if run['input'].get('runtime')=='lite':
                    from .lite_runtime import ReviewRunner
                    output=await ReviewRunner(pipe).execute(run['input'],resume,questions,retry_rq)
                else:
                    async with AsyncSqliteSaver.from_conn_string(str(self.settings.data/'checkpoints.sqlite3')) as saver:
                        graph=pipe.graph(saver);config={'configurable':{'thread_id':rid},'recursion_limit':64}
                        if retry_rq is not None:
                            checkpoint=await graph.aget_state(config)
                            rows=dict(checkpoint.values.get('rq_evidence',{}))
                            sections=dict(checkpoint.values.get('sections',{}))
                            if (sections.get(retry_rq,{}).get('retryable')
                                    and rows.get(retry_rq,{}).get('status')!='failed'):
                                sections.pop(retry_rq)
                                config=await graph.aupdate_state(config,{'sections':sections},as_node='rq_evidence')
                            else:
                                rows.pop(retry_rq,None)
                                config=await graph.aupdate_state(config,{'rq_evidence':rows,'retry_rq':retry_rq},as_node='rq_search')
                            output=await graph.ainvoke(None,config)
                        elif resume:
                            checkpoint=await graph.aget_state(config)
                            if not checkpoint.values:raise ValueError('没有可恢复检查点，请重新创建任务')
                            if not checkpoint.next and checkpoint.values.get('result'):
                                output=checkpoint.values
                            else:
                                output=await graph.ainvoke(Command(resume=questions) if questions is not None else None,config)
                        else:
                            output=await graph.ainvoke({'request':run['input']},config)
                if run['input']['mode']=='review' and output.get('__interrupt__'):
                    pause=output['__interrupt__'][0].value
                    if isinstance(pause,dict) and pause.get('step')=='library':
                        draft={'workflow':'review_library','papers':output['papers'],'source_status':output['source_status']}
                        store.update(rid,result=draft,status='awaiting_library',stage='library')
                        store.event(rid,'library','status','论文已保存，可以继续检索或生成RQ草稿')
                        return
                    draft={'workflow':'review_draft','papers':output['papers'],
                           'paper_summaries':output['cards'],'review_plan':output['plan']}
                    store.update(rid,result=draft,status='awaiting_rq',stage='confirm_rq')
                    store.event(rid,'confirm_rq','status','请检查逐篇总结及写作框架，编辑并确认RQ')
                    return
                result=output['result']
                status='needs_review' if result['warnings'] or result['critique']['needs_revision'] else 'completed'
                store.update(rid,result=result,status=status,stage='finished')
                store.event(rid,'finished','status',{'status':status,'report_ready':True})
        except asyncio.CancelledError:
            store.update(rid,status='cancelled',error='用户取消，已保留最近检查点')
            store.event(rid,'cancelled','status','用户取消；如需继续可恢复最近检查点')
        except Exception as exc:
            # Error messages are deliberately curated. Never persist HTTP headers/key.
            from .llm import ModelError
            if isinstance(exc,ModelError):message=str(exc)
            elif str(exc)=='REVIEW_TIME_BUDGET_EXCEEDED':message='任务累计执行时间已达上限，已保留最近检查点'
            elif str(exc)=='TOKEN_BUDGET_EXCEEDED':message='任务累计 Token 已达上限，已保留最近检查点'
            elif isinstance(exc,ValueError) and str(exc)=='MODEL_CALL_BUDGET_EXCEEDED':message='模型调用次数已达上限，已保留最近检查点'
            elif isinstance(exc,ValueError) and len(str(exc))<180 and not any(v in str(exc).lower() for v in ('input_value','api_key','bearer')):message=str(exc)
            else:message='任务执行失败：'+type(exc).__name__+'；请核对输入或从检查点重试'
            store.update(rid,status='failed',error=message)
            store.event(rid,'failed','error',message)
    def cancel(self,rid):
        task=self.tasks.get(rid)
        if task:
            self.store.update(rid,status='cancelled',error='用户取消，已保留最近检查点')
            self.store.event(rid,'cancelled','status','已请求取消任务')
            task.cancel();return True
        return False
    async def close(self):
        active=list(self.tasks.values())
        for task in active:task.cancel()
        if active:await asyncio.gather(*active,return_exceptions=True)

