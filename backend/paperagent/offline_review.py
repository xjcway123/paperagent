"""Synthetic review fixtures. The real graph, scheduler and critique logic still run.

No API client, publication lookup or network fallback. The identifiers are test-only.
"""
import json
import re

from .llm import ModelError
from .models import Paper


TOPIC = "检索系统中的精确率、召回率与推理延迟"
QUESTIONS = [
    "短查询的精确率与召回率分别是多少？",
    "短查询和长查询的精确率有何差异？",
    "批量重排时的推理延迟是多少？",
    "缓存命中时的推理延迟是多少？",
    "单次查询的能耗是多少？",
]
QUERIES = [
    "short query retrieval benchmark", "short and long precision",
    "batched reranking latency", "cache hit latency", "energy per query",
]
RECALL_QUERY = "missing recall on short queries"
ENERGY_QUERY = "joules consumed per retrieval"
# key -> aspect, year, synthetic abstract, corresponding statement
FIXTURES = {
    "A": ("短查询精确率", 2025, "Precision was 82% for short queries.", "模拟摘要报告短查询精确率为 82%。"),
    "B": ("长查询精确率", 2025, "Precision was 74% for long queries.", "模拟摘要报告长查询精确率为 74%。"),
    "C": ("短查询召回率", 2025, "Recall was 91% for short queries.", "模拟摘要报告短查询召回率为 91%。"),
    "D": ("批量重排延迟", 2025, "Inference took 28 ms during batched reranking.", "模拟摘要中，批量重排时的推理延迟为 28 毫秒。"),
    "E": ("缓存命中延迟", 2025, "Inference took 14 ms on cache hits.", "模拟摘要中，缓存命中时的推理延迟为 14 毫秒。"),
    "F": ("检索系统综述", 2025, "This survey reviews retrieval benchmarks and latency measurements.", "模拟综述涵盖检索基准与延迟测量。"),
    "G": ("批量重排延迟", 2026, "The new batch protocol took 21 ms during reranking.", "新增模拟摘要中，采用新批量重排方案时延迟为 21 毫秒。"),
}
BY_ABSTRACT = {data[2]: key for key, data in FIXTURES.items()}
SPECS = [("AC", 5), ("AB", 4), ("DG", 4), ("E", 3), ("", 2)]


def _kind(question):
    if question in QUESTIONS:
        return QUESTIONS.index(question)
    for i, pattern in ((4, "能耗|energy|joule"), (3, "缓存|cache"), (2, "延迟|重排|latency"),
                       (0, "召回|recall"), (1, "精确|precision")):
        if re.search(pattern, question, re.I):
            return i
    return None


def _paper(key):
    aspect, year, abstract, _ = FIXTURES[key]
    return Paper(title=f"模拟文献 {key} · {aspect}", year=year, abstract=abstract,
                 doi="10.0000/paperagent-demo-" + key.lower(), source="offline",
                 sources=["offline"], verification="synthetic",
                 publication_type="review" if key == "F" else "synthetic").model_dump()


class DemoSearch:
    async def search(self, query, sources, limit):
        q = " ".join(query.lower().split())
        if q == RECALL_QUERY or q == "召回率":
            keys = "C"
        elif "extra" in q or "新增" in q or "2026" in q:
            keys = "G"
        elif q in ("retrieval benchmark", TOPIC):
            keys = "ABDE"
        elif "survey" in q:
            keys = "F"
        elif q in QUERIES:
            keys = ("AB", "AB", "D", "E", "")[QUERIES.index(q)]
        else:
            k = _kind(q)
            keys = ("C", "AB", "D", "E", "")[k] if k is not None else ""
        rows = [_paper(key) for key in keys[:limit]]
        return rows, [{"source":"offline", "query":query, "status":"succeeded",
                       "rows":len(rows), "cached":False, "synthetic":True}]


def _rows(papers, allowed):
    out = []
    for paper in papers:
        key = BY_ABSTRACT.get(paper.get("abstract"))
        if key and key in allowed:
            out.append({"paper_id":paper["id"], "summary":FIXTURES[key][3],
                        "quote":FIXTURES[key][2]})
    return out


class DemoModel:
    async def chat(self, messages, tools=None):
        names = {tool["function"]["name"] for tool in (tools or [])}
        if not {"save_search_plan", "search_papers"} <= names:
            raise ModelError("离线样例只模拟固定研究问题的工具调用。")
        request = json.loads(next(m["content"] for m in messages if m["role"] == "user"))
        k = _kind(request["question"])
        if k not in (0, 4):
            raise ModelError("此问题无固定补检脚本。")
        gaps = request.get("gaps") or []
        step = sum(m["role"] == "tool" for m in messages)
        if step == 0:
            name, args = "save_search_plan", {"steps":["补查" + "、".join(gaps)]}
        elif step == 1:
            name, args = "search_papers", {"query":RECALL_QUERY if k == 0 else ENERGY_QUERY}
        else:
            return {"content":"离线补检完成，等待重新核对证据。", "tool_calls":[]}
        return {"content":None, "tool_calls":[{"id":f"demo_{k}_{step}", "type":"function",
                "function":{"name":name, "arguments":json.dumps(args, ensure_ascii=False)}}]}

    async def json(self, messages, schema):
        payload = json.loads(messages[-1]["content"])
        name = schema.__name__
        if name == "SearchQueries":
            value = {"topic":"retrieval benchmark", "review":"retrieval survey"}
        elif name == "Cards":
            value = {"cards":_rows(payload, FIXTURES)}
        elif name == "ReviewPlan":
            match = re.search(r"恰好包含(\d+)个", messages[0]["content"])
            count = int(match.group(1)) if match else 5
            ids = payload.get("allowed_framework_ids") or []
            reference = f" [{ids[0]}]" if ids else ""
            value = {"framework":"离线模拟。先比较精确率与召回率，再核对不同延迟条件，最后检查能耗证据。" + reference,
                     "questions":[{"question":q, "query":query} for q, query in zip(QUESTIONS[:count], QUERIES)]}
        elif name == "EditedQueries":
            values = [_kind(q) for q in payload]
            if None in values:
                raise ModelError("离线样例未覆盖此研究问题。")
            value = {"queries":[QUERIES[i] for i in values]}
        elif name in ("ReviewAssessment", "Screening", "EvidenceRows", "GapQuery"):
            k = _kind(payload["question"])
            if k is None:
                raise ModelError("离线样例未覆盖此研究问题。")
            keys, priority = SPECS[k]
            rows = _rows(payload.get("papers", []), keys)
            if name == "ReviewAssessment":
                aspects = list(dict.fromkeys(FIXTURES[key][0] for key in keys)) or ["单次查询能耗"]
                value = {"priority":priority, "aspects":aspects,
                         "rows":[{**row, "aspect":FIXTURES[BY_ABSTRACT[row["quote"]]][0]} for row in rows],
                         "next_query":RECALL_QUERY if k == 0 else ENERGY_QUERY if k == 4 else QUERIES[k]}
            elif name == "GapQuery":
                value = {"query":ENERGY_QUERY if k == 4 else QUERIES[k]}
            else:
                value = {"rows":rows}
        elif name == "AbstractReview":
            value = {"rows":[{"id":c["id"], "reason":"核对固定模拟摘要与陈述。",
                    "verdict":"supported" if c["quote"] in BY_ABSTRACT and
                    c["claim"] == FIXTURES[BY_ABSTRACT[c["quote"]]][3] else "unsupported"}
                    for c in payload["claims"]]}
        elif name == "SectionDraft":
            claims = [{"text":c["summary"], "evidence_ids":[c["id"]],
                       "aspects":[FIXTURES[BY_ABSTRACT[c["quote"]]][0]]} for c in payload["evidence"]]
            if _kind(payload["question"]) == 2 and "previous" not in payload:
                for claim in claims:
                    claim["text"] = claim["text"].replace("批量重排时的", "").replace("采用新批量重排方案时", "")
            value = {"claims":claims}
        elif name == "SectionVerdict":
            incomplete = (_kind(payload["question"]) == 2 and
                          any("批量重排" not in c["text"] for c in payload["draft"]["claims"]))
            value = {"approved":not incomplete, "issues":["遗漏批量重排条件，请限定延迟数据的适用范围。"] if incomplete else []}
        else:
            raise ModelError("此模型结构没有离线示例。")
        return schema.model_validate(value).model_dump()

