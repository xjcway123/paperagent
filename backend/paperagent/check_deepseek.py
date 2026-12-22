"""Small real JSON-mode probe. Never prints credentials or raw HTTP errors."""
import asyncio, json
from pydantic import BaseModel
from .settings import Settings
from .store import Store
from .llm import DeepSeek, ModelError

class Probe(BaseModel):
    ok: bool

async def main():
    settings=Settings();store=Store(settings.data/'slr')
    rid=store.create({'mode':'deepseek_probe'})
    try:
        result=await DeepSeek(settings,store,rid).json([
            {'role':'system','content':'Return JSON exactly {"ok":true}.'},
            {'role':'user','content':'API connectivity test; no document data.'}],Probe)
        if result['ok'] is not True:raise ModelError('探针返回值未通过')
        store.update(rid,status='completed',result=result)
        summary={'success':True,'model':settings.model,'json_mode':True,
                 'calls':store.get(rid)['model_calls'],'usage':store.get(rid)['usage']}
    except ModelError as exc:
        store.update(rid,status='failed',error=str(exc));summary={'success':False,'error':str(exc)}
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':asyncio.run(main())
