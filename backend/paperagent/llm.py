import asyncio,json,time
from urllib.parse import urlparse
import httpx

class ModelError(RuntimeError):pass

class DeepSeek:
    def __init__(self,settings,store,rid,transport=None):
        self.settings=settings;self.store=store;self.rid=rid;self.transport=transport
        parsed=urlparse(settings.base_url)
        if parsed.scheme!='https' or parsed.hostname!='api.deepseek.com':
            raise ModelError('第一版只向https://api.deepseek.com发送模型请求')
    async def chat(self,messages,tools=None,json_mode=False):
        if not self.settings.api_key:raise ModelError('DEEPSEEK_API_KEY未配置')
        payload={'model':self.settings.model,'messages':messages,'temperature':0.2,'max_tokens':4500,
                 'thinking':{'type':'disabled'},'stream':False}
        if tools:payload.update(tools=tools,tool_choice='auto')
        if json_mode:payload['response_format']={'type':'json_object'}
        async with httpx.AsyncClient(timeout=self.settings.timeout,transport=self.transport) as client:
            for attempt in range(2):
                self.store.use_model(self.rid,self.settings.max_model_calls,self.settings.task_token_limit)
                started=time.perf_counter()
                outcome='network_error'
                try:
                    response=await client.post(self.settings.base_url.rstrip('/')+'/chat/completions',json=payload,
                                               headers={'Authorization':'Bearer '+self.settings.api_key})
                    outcome='http_'+str(response.status_code)
                except httpx.TimeoutException:raise ModelError('DeepSeek请求超时，可从最近检查点恢复') from None
                except httpx.HTTPError:raise ModelError('DeepSeek网络连接失败') from None
                finally:
                    if hasattr(self.store, 'event'):
                        self.store.event(self.rid,'model','model_attempt',{
                            'outcome':outcome,'elapsed_ms':round(1000*(time.perf_counter()-started))})
                if response.status_code in (429,500,502,503,504) and attempt==0:
                    await asyncio.sleep(2);continue
                if response.status_code==401:raise ModelError('DeepSeek密钥无效或无访问权限')
                if response.status_code==402:raise ModelError('DeepSeek账户余额不足')
                if response.status_code>=400:raise ModelError('DeepSeek接口错误 HTTP '+str(response.status_code))
                try:
                    value=response.json()
                    # A truncated/invalid answer still consumed billed tokens.
                    self.store.add_usage(self.rid,value.get('usage') or {})
                    choice=value['choices'][0]
                    if choice.get('finish_reason')=='length':raise ModelError('模型输出被截断，请缩小任务范围')
                    message=choice['message']
                    if not message.get('content') and not message.get('tool_calls'):raise ValueError('empty')
                    return {k:v for k,v in message.items() if k in ('role','content','tool_calls')}
                except (ValueError,KeyError,IndexError):raise ModelError('DeepSeek返回了空内容或不支持的响应结构') from None
    async def json(self,messages,schema):
        history=list(messages)
        for attempt in range(2):
            message=await self.chat(history,json_mode=True)
            try:return schema.model_validate(json.loads(message['content'])).model_dump()
            except (ValueError,KeyError,TypeError) as exc:
                if attempt:raise ModelError('模型JSON未通过结构校验，已停止而非使用虚构默认结果') from None
                errors=[{'location':list(e['loc']),'type':e['type']} for e in exc.errors()] if hasattr(exc,'errors') else [{'type':type(exc).__name__}]
                history += [{'role':'assistant','content':message.get('content') or ''},
                            {'role':'user','content':'上次JSON结构不合法。按schema修复，不增加新事实。错误位置：'+json.dumps(errors,ensure_ascii=False)+'；schema：'+json.dumps(schema.model_json_schema(),ensure_ascii=False)}]
