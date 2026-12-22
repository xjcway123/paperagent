"""Small async runtime. No LangGraph or Deep Agents executor on this path."""
import asyncio
import json
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from .llm import ModelError


class Provider(Protocol):
    async def chat(self, messages, tools=None) -> dict: ...


class Empty(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Plan(Empty):
    steps: list[str] = Field(min_length=1, max_length=3)


class Query(Empty):
    query: str = Field(min_length=3, max_length=180)


SCHEMAS = {"save_search_plan": Plan, "read_research_memory": Empty, "search_papers": Query}


class AgentLoop:
    """A turn commits one assistant message and every matching tool result together."""
    def __init__(self, provider: Provider, tools, turns, *, emit=None, before=None, after=None,
                 timeout=120, context_chars=16000):
        self.provider = provider
        self.turns = turns
        self.timeout = timeout
        self.limit = context_chars
        self.emit = emit or (lambda *args: None)
        self.before, self.after = before, after
        self.tools = {fn.__name__:fn for fn in tools}
        if not self.tools.keys() <= SCHEMAS.keys():
            raise ValueError("Unknown tool")
        self.schemas = [{"type":"function","function":{"name":name,"description":fn.__doc__ or name,
                         "parameters":SCHEMAS[name].model_json_schema()}} for name,fn in self.tools.items()]
        self.pending = []

    def steer(self, text):
        if not text.strip() or len(text)>500 or len(self.pending)>=4:
            raise ValueError("Invalid steering message")
        self.pending.append({"role":"user","content":text.strip()})

    def context(self, prefix, groups):
        # Drop oldest complete turns only. Never orphan a tool response.
        remaining = self.limit - len(json.dumps(prefix,ensure_ascii=False))
        kept = []
        for group in reversed(groups):
            remaining -= len(json.dumps(group,ensure_ascii=False))
            if remaining < 0:
                if not kept:
                    raise ModelError("最近工具轮次超过上下文预算")
                break
            kept.append(group)
        if remaining < 0 and not groups:
            raise ModelError("输入超过上下文预算")
        return prefix + [m for g in reversed(kept) for m in g]

    def validate(self, calls, seen):
        if not isinstance(calls,list) or len(calls)>6:
            raise ModelError("工具批次不合法")
        batch=[]
        for call in calls:
            try:
                ident, fn = call["id"],call["function"]
                name = fn["name"]
                if not isinstance(ident,str) or not ident or ident in seen or name not in self.tools:
                    raise ModelError("未授权工具或重复调用编号")
                args=SCHEMAS[name].model_validate_json(fn["arguments"]).model_dump()
                if name=="search_papers" and ("://" in args["query"] or len(args["query"].strip())<3):
                    raise ModelError("检索词不合法")
            except (KeyError,TypeError,ValidationError) as exc:
                raise ModelError("工具参数格式不合法") from exc
            seen.add(ident)
            batch.append((ident,name,args))
        return batch

    async def run(self, system, request):
        prefix=[{"role":"system","content":system},{"role":"user","content":request}]
        groups,seen=[],set()
        for turn in range(1,self.turns+1):
            self.emit("turn",{"turn":turn})
            messages=self.context(prefix,groups)
            if self.pending:
                groups.append(self.pending)
                self.pending=[]
                messages=self.context(prefix,groups)
            reply=await self.provider.chat(messages,tools=self.schemas)
            calls=reply.get("tool_calls") or []
            if not calls and not self.pending:
                if not reply.get("content"):
                    raise ModelError("模型返回空内容")
                return reply["content"]
            batch=self.validate(calls,seen)
            group=[{"role":"assistant","content":reply.get("content"),"tool_calls":calls}]
            for ident,name,args in batch:
                start=perf_counter()
                self.emit("tool_start",{"name":name,"turn":turn})
                outcome="error"
                try:
                    if self.before and self.before(name,args) is False:
                        raise ModelError("工具已被策略阻止")
                    result=await asyncio.wait_for(self.tools[name](**args),timeout=self.timeout)
                    if self.after:
                        result=self.after(name,result)
                    outcome="returned"
                except TimeoutError:
                    raise ModelError("工具执行超时") from None
                finally:
                    self.emit("tool_end",{"name":name,"turn":turn,"status":outcome,
                                         "ms":round((perf_counter()-start)*1000)})
                group.append({"role":"tool","tool_call_id":ident,"content":result})
            groups.append(group)
        raise ModelError("已达到此RQ的规划轮次上限")


@dataclass
class Pause:
    value: object


class ReviewRunner:
    """Persist next node and state in one SQLite transaction, including pauses."""
    transitions={"inherit":("restore","rq_search"),"collect":("collect","library"),
                 "collect_more":("add_papers","library"),"summaries":("read","framework"),
                 "framework":("framework","confirm_rq"),"rq_search":("expand","rq_evidence"),
                 "rq_evidence":("collect_evidence","rq_critic"),"rq_critic":("critique","rq_synthesis"),
                 "rq_synthesis":("synthesize","done")}

    def __init__(self,pipe):
        self.pipe=pipe
        self.key="lite-review-v1:"+pipe.rid

    async def execute(self,request,resume=False,questions=None,retry=None):
        pipe=self.pipe
        if resume or retry is not None:
            saved=pipe.store.cached(self.key,max_age=None)
            if not saved:
                raise ValueError("没有可恢复的 Python 检查点")
            state,node=saved["state"],saved["next"]
        else:
            state={"request":request}
            node="inherit" if pipe.parent else "collect"
        if retry == "":
            node="rq_evidence"
        elif retry:
            item=state["rq_evidence"][retry]
            section=state["sections"].pop(retry,None) or {}
            state.pop("result",None)
            if section.get("retryable") and item.get("status")!="failed":
                node="rq_critic"
            else:
                del state["rq_evidence"][retry]
                state["retry_rq"]=retry
                node="rq_evidence"
        def checkpoint():
            pipe.store.cache(self.key,{"next":node,"state":state})
        if not resume or retry is not None:
            checkpoint()
        for _ in range(64):
            if node=="done":
                return state
            if node in ("library","confirm_rq"):
                library=node=="library"
                if questions is None:
                    return {**state,"__interrupt__":[Pause({"step":"library"} if library else "请确认研究问题")]}
                if library:
                    state["library_query"]=questions.get("query") or ""
                    node="collect_more" if state["library_query"] else "summaries"
                else:
                    state["approved_questions"]=questions
                    node="rq_search"
                questions=None
            else:
                method,next_node=self.transitions[node]
                start=perf_counter()
                state.update(await getattr(pipe,method)(state))
                pipe.store.event(pipe.rid,node,"lite_node",{"elapsed_ms":round((perf_counter()-start)*1000)})
                node=next_node
            checkpoint()
            await asyncio.sleep(0)
        raise ValueError("Python 工作流超过步骤上限")


