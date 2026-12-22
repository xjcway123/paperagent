# 主题综述双运行时

双击项目根目录的 start-demo.cmd，打开本地工作台，选择「离线示例」，点击「Python Lite」或「LangGraph」，再点「运行离线示例」。检查论文库后点击「生成 5 个 RQ」，再点「确认 RQ 并开始补检」。任务标题展示实际运行时。固定样例 RQ5 故意缺少证据，因此最终状态为 needs_review。历史任务默认保持 LangGraph，续写沿用父任务的引擎。切换时新建任务，不在两种格式之间迁移检查点。

## 用 API 创建离线任务

POST /api/runs，请设置 Content-Type 为 application/json，X-PaperAgent 为 local。

    {"topic":"离线检索对照","mode":"review","offline_review":true,"agentic_search":true,"runtime":"lite"}

省略 runtime 或设置为 langgraph 即走原路径。在线综述还要设置 advanced_review 为 true，并使用现有的后端密钥配置。其他任务类型不接受 lite。

## 架构和边界

参考 [Pi 的 agent-loop.ts](https://github.com/earendil-works/pi/blob/main/packages/agent/src/agent-loop.ts) 中的多轮工具执行、上下文变换、轮次间干预和调用前后钩子。Python 实现不依赖 Pi 服务。未复刻 Pi 全部功能。

- service.py 按任务选择执行器。lite_runtime.py 的 ReviewRunner 直接调用 AdvancedReview 业务方法，使用独立的 SQLite 键记录下一节点与业务状态。论文库和问题确认会暂停，失败可以从最近完成的节点恢复。中断节点可能重放，不承诺外部调用恰好一次。
- research_harness.py 把同一组内部计划、记忆和学术检索函数交给不同引擎。Lite 使用 AgentLoop 与异步 chat 协议，按批校验工具编号、白名单和参数，再顺序执行。问题间并发交给原调度器。时间限制、来源限制、搜索去重和调用预算继续生效。
- 上下文按序列化字符数限制，保留系统指令与研究问题，按完整工具轮次淘汰历史。steer、before 和 after 是 Python 调用接口，未增加网页实时插话功能。任务事件含 lite_node、lite_turn、lite_tool_start 和 lite_tool_end，不记录额外工具正文。
- Lite 不调用 LangGraph 构图和 Deep Agents 执行器，但共用业务模块仍会导入相关依赖。项目依赖无需卸载。仅验证本地模拟模型与来源，不涉及线上费用或真实模型精度。

## 复现

在 PaperAgent 目录的 PowerShell 执行以下命令。实验用临时目录隔离每次任务。测试环境变量仅在当前终端生效。

    $env:PAPERAGENT_DEMO_ONLY="1"
    $env:PAPERAGENT_DATA=Join-Path $env:TEMP ([guid]::NewGuid().ToString())
    .\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
    .\.venv\Scripts\python.exe compare_runtime.py
    npm.cmd --prefix frontend run build

compare_runtime.py 直接调用 RunService.execute，分别开启、关闭智能体补检。每组每个引擎先预热 1 次，然后交替执行顺序测 6 对。入库后累计三个执行阶段的墙钟时间，排除手动等待、浏览器和 HTTP 轮询。每次比较报告 SHA-256、引用文献 ID、五个段落的评审状态和研究追踪的工具名序列。失败会返回非零退出码。原始文件 docs/runtime_comparison.json 会在重跑时更新。时延包括 SQLite、调度和模拟业务，不能直接代表纯框架开销或线上性能。
