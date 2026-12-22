# PaperAgent

**从研究问题追溯到论文原文。** PaperAgent 是一个本地文献调研工作台。它把检索、筛选、取证和复核分开，让你能检查每个结论引用了哪篇论文，以及哪些问题仍缺少证据。

[运行演示](#运行演示) · [双运行时对照](#双运行时对照) · [API 示例](docs/Python_Runtime.md) · [后端测试](backend/tests)

## 工作流程

~~~mermaid
flowchart LR
  A[研究主题] --> B[检索与筛选]
  B --> C[确认研究问题]
  C --> D[提取证据]
  D --> E{证据充分吗}
  E -->|否| F[按缺口补检]
  F --> G[复核或标记待审]
  E -->|是| G
  G --> H[带引用的报告]
~~~

| 环节 | 设计选择 | 源码 |
|---|---|---|
| 检索 | 将论文搜索封装为 MCP 工具，约束来源和查询次数，减少重复请求 | [MCP 搜索](backend/paperagent/mcp_search.py) |
| 筛选 | 将检索规划、候选筛选、证据覆盖拆成独立技能 | [Skills](backend/paperagent/skills) |
| 核验 | 核对引文、数值与单位，保留需要人工判断的证据缺口 | [证据校验](backend/paperagent/evidence_verifier.py) |
| 恢复 | 用 SQLite 保存任务状态，前端通过 SSE 接收进度 | [任务服务](backend/paperagent/service.py) |

## 运行演示

准备 Windows、Python 3.11+、Node.js 22.12+ 和 npm。首次安装需要联网，离线演示无需模型密钥。

~~~powershell
git clone https://github.com/xjcway123/paperagent.git
cd paperagent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.lock.txt
npm --prefix frontend ci
npm --prefix frontend run build
.\start-demo.cmd
~~~

打开 [本地演示](http://127.0.0.1:17867)，选择「离线示例」和「Python Lite」，运行示例后生成 5 个研究问题，确认并开始补检。

**如何判断演示正常？** 固定样例有意让第 5 个问题缺少证据。任务最终标记为 `needs_review`，你可以据此检查系统如何处理证据不足。演示使用固定材料，不能用于评价实时检索质量。

## 双运行时对照

同一任务可以交给 [Python Lite](backend/paperagent/lite_runtime.py) 或 [LangGraph](backend/paperagent/workflow.py)。切换引擎时新建任务，两者的检查点格式独立。

~~~powershell
.\.venv\Scripts\python.exe compare_runtime.py
~~~

[对照脚本](compare_runtime.py) 分别回放固定检索和自主补检两种场景。每个场景交替执行两个引擎，首轮预热，保留 6 轮配对结果。脚本比较报告哈希、引用、问题处理结果和工具调用，并记录耗时中位数。

输出写入 `docs/runtime_comparison.json`，重复运行会覆盖上次结果。若输出不一致，脚本以非零状态退出。离线耗时不包含外部搜索与模型响应时间。

## 在线研究

在本机配置环境变量 `DEEPSEEK_API_KEY`，按需设置 `DEEPSEEK_MODEL`，然后执行 `.\start.cmd`，访问 [本地工作台](http://127.0.0.1:17865)。在线模式会向外部服务发送研究主题及相关材料，可能产生费用。请只使用有权处理的文献，并在导出前核对原文和引用。
