# PaperAgent · 论文调研工作台

输入研究主题，使用 **LangGraph + DeepSeek + FastAPI + React/TypeScript** 完成检索规划、阅读取证、报告撰写、证据校对与研究汇总。项目可独立运行，不依赖这段聊天。

也可选择 **DeepSeek · 上传论文自动分析**：上传其他文本型研究论文后，自动识别研究问题、类型和方法，并生成有原文证据的分析协议。操作及范围见 [自动论文分析](docs/自动论文分析.md)。

当前为可运行的本地MVP。已完成离线演示、真实文献源检索和DeepSeek七步SLR抽取。通用五角色调研有协议模拟测试；真实模型验收范围见`docs/validation.json`。演示模式不会冒充真实模型运行。

## 直接使用

本机依赖和前端构建已准备好。当前可访问：

**http://127.0.0.1:17865**

以后在项目目录双击 `start.cmd`，保持服务窗口运行，然后打开以上地址。默认只监听本机，不是公网服务。8765端口在本机被Windows保留，所以使用17865。

### 没有密钥

选择“离线演示”并开始研究。它使用固定的公开论文元数据和人工概述，展示LangGraph流程、任务持久化、引用关联与导出，**不表示对输入主题做了实时检索或真实综述**。

### 配置DeepSeek

1. 用编辑器打开项目根目录 `.env`。没有该文件时复制 `.env.example`。
2. 在本机填入 `DEEPSEEK_API_KEY`，不要把真实密钥发到聊天、提交到Git或填入网页。
3. 默认 `DEEPSEEK_BASE_URL=https://api.deepseek.com`，模型名称为当前官方文档使用的 `deepseek-flash`，也可按账户实际可用模型修改。
4. 停止旧服务并重新运行 `start.cmd`，页面右上角将显示已配置模型。
5. 选择“DeepSeek · 在线研究”。公开元数据、摘要和研究主题会发送给DeepSeek，按账户接口计费。每个任务最多12次模型请求，每次最多重试一次，超时或超预算停止。

第一版仅接受DeepSeek官方HTTPS域名，不会把密钥转发到任意中转地址。上传PDF相关片段只有勾选明确授权后才发送给DeepSeek；未授权时只使用文件名等元数据，PDF文本留在本机。

## 安装到新环境

需要Windows、Python 3.11+、Node.js 22.12+和npm。源码包不包含虚拟环境、node_modules、密钥或你的任务数据库，但包含构建好的网页。

双击 `setup.cmd` 安装锁定依赖并重新构建前端，然后双击 `start.cmd`。脚本只创建项目内的`.venv`，不修改全局Python包。

手动安装与启动：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.lock.txt
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe run.py
```

开发时后端运行`run.py`，前端在`frontend`下运行`npm run dev`（127.0.0.1:5173，代理到17865）。若修改后端端口，也需调整开发代理。服务是本机单进程原型；对公网部署前应另做身份认证、用户隔离与运维配置。

## 已实现的功能

- **检索规划与Tool Calling**：DeepSeek生成1–2个`search_papers`工具调用，后端验证工具名、参数、来源白名单和数量。工具结果作为`tool`消息回传阅读阶段。
- **文献来源**：arXiv和Crossref，保存查询、成功/失败、缓存及元数据来源；按DOI/arXiv强标识符去重，同标题不同标识符不强行合并。
- **元数据复核**：按稳定标识符再次查询，核对题名、第一作者和年份，分别记录verified/mismatch/manual_needed/not_found。arXiv记录按预印本处理，不冒充同行评审论文。
- **阅读证据**：读取可获取摘要，或用户明确授权的上传PDF命中片段。证据有ID、论文归属及PDF页码。模型返回的证据ID必须存在且属于该论文。
- **报告与校对**：Writer输出`[P1]`格式引用，Critic检查证据支持和引用；最多修订一次。引用ID仍无效时拒绝发布报告，语义问题未解决时保留“需复核”而非保证结论真实。
- **持久化与恢复**：任务、事件、用量、检索缓存保存到SQLite；LangGraph检查点单独持久化。失败或中断可从最近检查点恢复，调用预算跨恢复累计。
- **前后端**：FastAPI REST接口、SSE进度与事件游标；React/TypeScript展示任务历史、阶段、论文、证据和报告，支持取消、恢复和手机布局。
- **导出**：Markdown、任务JSON、BibTeX、RIS。引用格式化来自检索记录，未核验状态仍保留，不将格式化等同于引用真实性认证。
- **本地PDF**：文本型PDF、20MB以内、100页以内，按页切片并保留标题线索；使用BM25式词法排序检索相关片段。
- **网页七步SLR**：选择“DeepSeek · 论文七步流程”，上传2505.07425v1并授权后运行。SSE显示协议、检索、筛选、质量、抽取、综合、审计进度；逐篇抽取实时出现，结果页提供原句与PDF页码链接。刷新后可从历史任务重新打开。
- **动态论文协议**：新模式不限制指定PDF指纹，识别不同论文的RQ和方法，区分明确问题与推导问题，按当前协议抽取并显示原文。旧固定协议单独保留；不自动执行原文训练或实验。

## 流程

```text
Planner：确定检索式，提出受控工具调用
    ↓
Reader：执行检索、去重、复核、提取证据卡片
    ↓
Writer：基于卡片和证据写报告草稿
    ↓
Critic：程序引用检查 + 模型证据校对
    ├── 需要修改且未达上限 → Writer（最多一次）
    └── Synthesizer：确定性汇总、限制说明、参考文献
```

这是具有角色分工、受控工具调用和条件路由的工作流。Synthesizer是确定性汇总节点，不额外虚构一个独立模型代理。第一版没有并行自治Agent集群，也没有跨任务长期记忆。

网页的“论文七步流程”另用同一CLI协议图：协议确认→文献检索→纳排筛选→质量评价→模型抽取→综合报告→证据审计。它是针对指定论文版本的协议，不是任意论文自动生成SLR。上传原始PDF保存在本地`data/uploads/`，点击页码打开原文；运行中间结果位于`data/slr_runs/`。这些文件和密钥不进入交付包。

## 第一版边界

- 默认只读到论文元数据与摘要，不自动下载或阅读全文，不绕过付费墙。
- 没有OCR，扫描PDF会提示先做OCR。
- 没有Milvus、Redis、bge-m3或语义重排模型；当前持久化是SQLite，PDF检索是词法检索。不要把它们写进当前版本已实现的技术栈。
- 检索只覆盖本次实际请求成功的来源，不覆盖知网、Scopus、Web of Science等数据库。
- 引用编号存在、元数据匹配，不代表学术论断已经被证明；报告仍需人工核读原文。
- 模型指令限制、工具白名单和引用检查降低风险，但不保证抵御所有提示注入或幻觉。
- 一台机器、单用户、最多两个同时运行任务。任务文件留在本地`data/`，请勿上传到公开仓库。
- 取消通常在异步节点中断；单个同步PDF解析过程中不会立即停止。恢复是检查点级，不是逐token恢复；外部请求失败时可能重复执行最近节点，事件日志会保留。

## 验证

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s backend\tests -v
cd frontend
npm run build
npm audit --audit-level=high
```

真实检索源检查（不调用模型）：

```powershell
.\.venv\Scripts\python.exe -B examples\check_sources.py
```

`examples/live_source_check.json`保存本次真实小规模检索与元数据复核结果。`examples/demo_report.md`是浏览器导出的离线演示报告，`local_excerpt_demo.pdf`是人工合成的上传测试文件，不是学术论文。

完整验收状态见`docs/validation.json`，页面截图见`docs/workbench-preview.png`。其中模型协议、分支、检查点恢复等测试使用模拟模型；不能将测试通过写成“DeepSeek实测通过”或编造检索准确率。

## 接口与目录

接口文档：启动后访问 http://127.0.0.1:17865/docs 。创建/取消/恢复/上传请求需要`X-PaperAgent: local`，浏览器跨来源请求被限制到本机前端地址。

```text
backend/paperagent/
  main.py         FastAPI、SSE、本地访问约束、导出
  workflow.py     LangGraph节点、路由、证据检查
  llm.py          DeepSeek协议、重试、预算与错误处理
  sources.py      arXiv/Crossref检索、去重、元数据核对
  retrieval.py    PDF文本切片与词法检索
  store.py        SQLite任务、事件、缓存和文档
  service.py      异步任务、取消、检查点恢复
frontend/src/     React/TypeScript工作台
examples/         示例报告、真实来源连接检查、合成PDF
data/             本地运行数据，不进Git与源码包
```

## 官方参考

- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
- [DeepSeek API](https://api-docs.deepseek.com/)
- [DeepSeek Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/)
- [DeepSeek JSON Output](https://api-docs.deepseek.com/guides/json_mode/)
- [arXiv API](https://info.arxiv.org/help/api/user-manual.html)

## 简历如何表述

当前可写“基于LangGraph、FastAPI与React实现论文调研工作台，接入arXiv/Crossref检索、引用证据关联、SSE进度与SQLite检查点；实现DeepSeek工具调用适配并通过模拟协议测试”。真实密钥联调完成后，再写“完成DeepSeek真实端到端运行”。不添加尚未测量的准确率、性能提升或未实现组件。
# 论文协议演练入口

已增加针对 `2505.07425v1` 的七节点SLR流程。运行方式见 [论文流程演练](docs/论文流程演练.md)，默认不调用模型；`--deepseek`启用证据绑定抽取。结果分别见 [元数据演练报告](examples/slr_2505_07425/report.md)和[真实模型抽取报告](examples/slr_2505_07425_live/report.md)。这是独立命令行入口，不代表复现原作者全部57篇研究。


## 主题综述

输入主题，选择首轮论文上限并开始。程序先检索主题论文和相关综述，把去重后的题名和可用摘要保存到任务论文库。可展开论文查看摘要，或提交关键词继续检索；每个任务的论文库最多保存 60 篇。

点击「生成 5 个 RQ」后，程序展示逐篇总结、综述框架和五个问题。可手动修改、逐条润色、删除或新增，最多确认 10 个 RQ。确认后按各 RQ 补检、抽取原句并生成汇总。论文详情列出对应 RQ 的结论和原句，区分证据未匹配和该论文未进入抽取范围。失败的 RQ 可在证据表单独重跑。

## 固定检索与按需补检

确认 RQ 后，每个 RQ 先执行一次固定检索。程序根据摘要对候选做筛选，保留项必须提交与 RQ 相关的原文引文。只在已有论文与通过筛选的候选仍缺少会影响结论的关键证据时，才可以启动 Deep Agents。默认允许升级，取消勾选仍会保留固定检索和相关性筛选。

每个任务最多升级两个 RQ，按确认后的 RQ 顺序分配名额。每个升级最多一次额外学术检索、三轮 SDK 模型决策，筛选与证据抽取另计，HTTP 层仍有异常重试。网页的「检索计划与工具」显示固定查询、筛选原句、未纳入论文、证据缺口及额外调用。

六个已确认 RQ 的对照见 examples/deep_agents_hybrid_comparison.json。盲评是模型代理指标，费用比较不含盲评调用。

## 逐条证据核验

主题综述新任务默认逐条判断引文是否完整支持原主张。摘要不充分时，只通过可信 arXiv 标识请求对应开放 PDF，每个 RQ 最多尝试两篇，查询相关文本片段及其 PDF 页码。全文引文需与该页文本匹配，未得到支持的主张会列为证据不足，并从最终结论中移除。页面跳转到 PDF 原文页，不保留模型生成的页码。模型语义核验仍需人工复核；没有 arXiv 标识、PDF 不可用或抽样片段缺失均会记录。

六个 RQ 的配对对照见 examples/evidence_verification_comparison.json。

证据核验先检查引文、数字和研究问题的范围。评价指标可靠性问题需要评价指标或评估器证据。无参考评估与人工评估的比较需要同一句证据包含双方及直接比较。相同模型、RQ、主张、原句、来源摘要和规则版本可复用判定；全文的相同片段在一个 RQ 内只提交一次。完全相同的核验结果可在 24 小时内复用，临时错误不缓存为成功。对照见 examples/evidence_quality_optimized_comparison.json。
