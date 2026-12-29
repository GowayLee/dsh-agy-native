# dsh-agy-native

[English](./README.md) | [安全与合规边界说明](./SECURITY.md)

**面向 DeepSeek Harness（`dsh`）的零风控原生 LLM Provider，通过本机官方 Antigravity CLI（`agy acp --stdio`）接入 Google AI Pro / Ultra 订阅。**

本仓库是 [`GowayLee/dsh-agy-native`](https://github.com/GowayLee/dsh-agy-native)，即 [`weijiafu14/dsh-agy-native`](https://github.com/weijiafu14/dsh-agy-native)（MIT，上游作者保留）的 fork。本文描述 fork 的现状，它提供原生风格的 Provider 配置面（模型白名单、逐模型上下文窗口、默认思考档）、插件自持的隔离 AGY 数据目录与文件清理闭环、原样上报的终态，以及只建立在 `agy` 实测计数之上的用量上报。

![一张图看懂 DSH 与 AGY 协同原理](https://raw.githubusercontent.com/weijiafu14/dsh-agy-native/main/docs/how-one-turn-works.png)

## 适配器负责什么

`dsh-agy-native` 在 DSH 中注册一条 `LlmAdapter` 路由，让每一次上游请求都留在用户自己安装、Google 签名的 `agy` 二进制里，通过 Agent Client Protocol 往返。适配器负责四件事。

- **目录与路由。** 它发现订阅可用的模型，把同一模型家族的各思考档归为一个家族条目，再用一次 `session/set_model` 把 DSH 的 `(model, reasoningEffort)` 映射到精确的 `agy` 原始模型 ID。
- **会话与历史。** 每个对话持有一个 ACP 会话。重启后适配器恢复这个会话（`session/resume`，宿主不支持时退回 `session/load`），或者把 DSH 的消息历史重建进 `agy` 的 SQLite 轨迹。
- **工具执行交接。** 适配器通过回环 MCP 桥把会话里的 DSH 工具挂成 `agy` 的原生工具，把每次工具调用交给 DSH 执行，再把结果送回。全部工具都在 DSH 的审批策略下执行，`agy` 的内置工具保持关闭。
- **原样上报。** ACP 的每个 `stopReason`、流中断提示、上游 `429` / `403` 横幅与用量计数，都按 `agy` 产生时的样子到达 DSH。

这四件事之外的能力都不在适配器的范围内。它不做 OAuth 抓取，不直接请求 `cloudcode-pa`，不原位修补 `agy` 轨迹，不处理原生音频，不隐式重问空回复，不提供 doctor CLI，也不开放工作池大小配置。

## 环境准备

1. Node.js `>= 22.13.0`，DeepSeek Harness `0.4.0-alpha.1` 或更新版本（`@deepseek-ai/dsh-llm`、`@deepseek-ai/dsh-attachment`）。
2. 已安装官方 Antigravity CLI（`agy`，例如 `~/.local/bin/agy`）并用 `agy login` 完成登录。适配器为自己拉起的进程钉住 `AGY_CLI_DISABLE_AUTO_UPDATE=true`，原因是 CLI 的后台自升级会在常驻 ACP 宿主运行时替换二进制文件，随后每个新会话都会失败。升级由用户自己执行 `agy update`，运行中的旧宿主会在下一次请求时退役。

## 安装

构建 fork，再以本地包的形式加入 profile：

```bash
git clone https://github.com/GowayLee/dsh-agy-native.git
cd dsh-agy-native
npm ci
npm test
npm pack
dsh plugin --profile web add -w ./dsh-agy-native-<version>.tgz
```

插件自带的 `cordis.patch.yml` 注册了 provider 行 `agy-acp`。npm 上的 `dsh-agy-native` 发布线属于上游，fork 的改动先落在这里。

启用后在 DSH 模型选择器里选 **Antigravity（Google AI Ultra / Pro）**，再选模型家族与思考档。

## 配置

每个字段都是 **DSH 设置页 → 插件** 里的实时设置，volatile 字段在每次请求时读取，改动无需重启即可生效。同一份配置也可以写进 profile 的 `cordis.patch.yml`，针对插件行 `agy-acp` 的补丁行会整体替换它的 `config`。

```yaml
# ~/.dsh/profiles/web/cordis.patch.yml
- id: agy-acp
  config:
    # 只暴露这些家族，并按此顺序。留空（或不写）即暴露 agy 通告的全部家族。
    models:
      - id: gemini-4-neon
        reasoning: xhigh        # 该家族的默认思考档
      - id: gemini-4-helium
        contextWindow: 200000   # 绝对窗口，绕过 maxContextWindow
      - id: gemini-4-carbon
    reasoning: high             # 路由级默认档，用于行内未设 reasoning 的家族
    maxContextWindow: 500000    # 未配 contextWindow 的家族的窗口上限（0 = 不封顶）
    sessionRetentionDays: 7     # 插件自持数据目录的按龄清理天数（0 = 关闭）
```

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `providerId` | `"agy-acp"` | 注册到 `ctx.llm` 的 Provider 路由 ID。 |
| `providerName` | `"Antigravity (AGY ACP)"` | 选择器里的显示名，探测到订阅等级后显示为 `Antigravity (Google AI Ultra)`。 |
| `agyPath` | `""` | `agy` 的显式路径。留空时依次解析 `AGY_BIN`、`~/.local/bin/agy`、`PATH`。 |
| `workingDirectory` | `""` | 传给 `agy acp` 的工作目录。留空时使用固定的空目录 `$DSH_HOME/cache/dsh-agy-native/workspace`：`agy` 把 cwd 写进系统提示词，路径固定才能让重启或空闲回收后的 `session/resume` 继续命中前缀缓存。 |
| `idleMinutes` | `60` | ACP 会话闲置多少分钟后关闭，`0` 表示常驻。 |
| `batchWindowMs` | `25` | 把并发 MCP 工具调用合并成一个 DSH 并行批次的窗口。 |
| `startupTimeoutMs` | `30000` | `agy acp` 握手与 `session/new` 的超时。 |
| `requestTimeoutMs` | `0` | 单回合 prompt 超时，`0` 表示交给 DSH 的取消机制。 |
| `maxToolOutputBytes` | `0` | 单次工具输出经桥返回时的 UTF-8 安全字节上限，`0` 表示交给 DSH 处理。 |
| `maxContextWindow` | `500000` | 向 DSH 通告的窗口上限，作用于 `models` 里没有绝对 `contextWindow` 的家族，`0` 通告原始窗口。 |
| `reasoning` | – | 路由级默认思考档，可选 `low`、`medium`、`high`、`xhigh`。 |
| `models` | `[]` | 行为 `{ id, contextWindow?, reasoning? }`，`id` 是目录通告的家族 ID（如 `gemini-4-neon`）。 |
| `resumeSessions` | `true` | 重启后优先重新挂接已关闭的 ACP 会话（`session/resume`，否则 `session/load`），再考虑从历史重建。 |
| `sessionRetentionDays` | `7` | 插件自持数据目录内轨迹文件的保留天数，`0` 关闭按龄清理。 |

### 目录如何暴露给 DSH

- **白名单与顺序。** `models` 非空时，它既是 DSH 可选的家族集合，也是选择器里的顺序。路由从不查询白名单，`resolveModel()` 与 `stream()` 对存量会话正在使用的任何模型都继续服务，并带完整的思考档元数据。DSH 自己的选择器在为会话选定模型时核对这份暴露列表，因此从 `models` 移出的家族在已选定它的会话里继续可用，新的选择则选不到它。
- **窗口。** 行内的 `contextWindow` 原样通告，可高于也可低于 `maxContextWindow`。其余家族通告 `min(原始窗口, maxContextWindow)`，原始窗口取 `agy` 在 `usage_update.size` 里报告的大小（即使报告来自 `gemini-4-neon-xhigh` 这类非默认思考档，也记到所属家族名下），首次报告之前取模型家族的默认值。
- **默认思考档。** 家族的默认档依次取行内 `reasoning`、路由级 `reasoning`、家族自身的默认档。配置的档位只在家族提供它时采用，因此 `dsh-llm` 见到的默认档永远在家族的档位集合之内，被忽略的档位会写进日志。
- **钉住的家族。** `models` 点名的家族在某次 `agy` 目录探测中缺席时，它沿用上一份目录（启动时由磁盘缓存恢复）继续暴露，日志写明此事。探测抖动不会把 provider 的设置页标红，模型是否仍被服务由 `agy` 在 `session/set_model` 时决定。
- **变更通知。** 探测或设置编辑让暴露目录发生变化（ID、顺序、窗口、默认档、订阅等级）时，适配器发出 `llm/models-updated`，已打开的模型选择器随之刷新。

## 隔离数据目录与清理

`agy` 以 `--gemini-dir $DSH_HOME/cache/dsh-agy-native/gemini` 运行，插件引致 `agy` 写出的每个文件都落在插件自持的目录里，包括轨迹（`conversations/<id>.db*`、`brain/<id>/`、`annotations/<id>.*`）、日志（`log/acp-*.log`）与隐式状态。插件自身对用户的 `~/.gemini` 不读、不写、不清理，状态目录不是隔离目录时它拒绝一切删除。

文件经三条路径离开这个目录。

- **一次性会话**（目录探测、`compaction`、`ephemeral` 与标题请求，以及被冷重建取代的旧会话）在关闭时立即删除。
- **按龄清理。** 每小时至多一次，最新的 `.db*` 文件早于 `sessionRetentionDays` 的会话连同它的 brain 与 annotation 文件一起删除。会话以最新的数据库文件判龄，因为 SQLite 的 WAL 模式会持续更新 `-wal` 而 `.db` 保持旧时间。
- **摘要索引。** `conversation_summaries.db` 在一次删过会话的清理之后、或增长到剩余会话无法解释的体积时删除，删除只在没有会话、探测或 ACP 宿主活着挂在传输上时进行。

## 会话

一个对话持有一个 ACP 会话。会话热着时，DSH 的每一步只发送新消息（工具结果、新的用户回合），上下文由 `agy` 持有。重启后适配器恢复会话（`session/resume`，无 resume 的宿主用 `session/load`）。历史前缀发生变化时（压缩、fork、从别的 provider 切换模型），适配器把 DSH 消息重建进 `agy` 的 SQLite 数据库并加载该会话。历史图片以文字重放，新图片以图片块转发。

适配器在 `$DSH_HOME/state/dsh-agy-native/session-digests.json` 里记录每个 ACP 会话最后同步到哪一步历史。如果对话在会话空闲回收或 DSH 重启之后被原地回退（DSH 从更早的一条消息继续），轨迹里仍留着被丢弃的回合，适配器会重建而不是恢复。会话文件被删除时，对应条目一并从索引移除。

磁盘上的二进制被替换过的宿主继续服务它的存量会话，存量会话排空后退役，新会话开在新宿主上。

## 终态与用量

每个 `stopReason` 按原样上报。取消的回合是 `aborted`，`refusal` 是 `CONTENT_REFUSED`，空回复或纯空白回复是 `EMPTY_RESPONSE`（接下来由 DSH 的重试策略决定），其余未知值是 `INVALID_RESPONSE`。流里出现上游 `429` / `403` 横幅时，回合立刻取消并以不可重试的错误返回。宿主进程在回合中途退出时，适配器先等 stdout 排空、把 `agy` 临死前写出的最后一帧交给对应的请求，再以通用的退出错误拒绝其余挂起请求（最多等 2 秒）。适配器不会为了掩盖某个结果而重新提示 `agy`，也从不重试 `session/prompt`。

用量上报遵循 `agy 1.6.4` 的实测节奏（2026-12 对单步与多步工具回合的抓包）。`agy` 在 `session/prompt` 的每次模型调用之后发一个 `usage_update`，其 `_meta.antigravity.turnUsage` 是整个 prompt 至今的累计值，最后的 `PromptResponse.usage` 等于最后一个累计值。适配器据此为每一帧上报它与上一帧的精确差额。一个 prompt 内的各 chunk 之和等于 `PromptResponse.usage`，最后一个 chunk 是最后一次模型调用自身的上下文水位，这正是 `dsh-token-meter` 用来锚定的值。不带 `turnUsage` 的帧（prompt 开头的窗口通告）不产生上报，整段 prompt 都没有累计值的帧时，`PromptResponse.usage` 在结束时上报一次。这里没有任何估算，既没有按时间假设的缓存，也没有字符数启发式，更没有凭空生成的 `cacheReadTokens`。

在线协议上，`inputTokens` 不含 `cachedReadTokens`，`outputTokens` 已经包含 `thoughtTokens`，上报的总数是 `input + cachedRead + cachedWrite + output`。DSH 的每一步都是一次独立的 `stream()`，以 `finish(tool-calls)` 结束并落下自己的 assistant 消息，而 `agy` 对某一步的权威帧在该步的工具调用发出之前就到了，因此第 k 步的用量落在第 k 条流里。`dsh-token-ledger` 据此把每一步记为独立条目，一个回合的条目之和精确等于 `PromptResponse.usage`，`dsh-token-meter` 则锚定末步真实的单步水位。

ACP `initialize` 的 `clientInfo.version` 与 MCP 桥的 `serverInfo.version` 都上报本包的版本号。

## 工具路由

本机 CLI 支持 `--process-per-session` 时适配器启用它，使每个新建的 ACP 会话独立拉取自己的 MCP 目录，对话回合继续复用热会话（[ACP 参数参考](https://antigravity.google/docs/ide/extensions/acp/#flags)）。模型看到的是会话当前激活的 eager DSH 工具，名字形如 `mcp_dsh_<tool>`。激活的工具集在会话中途变化时，下一轮重建会话，让 `tools/list` 反映新集合。进入桥的权限只授予在该会话的桥上注册过的工具。`agy` 注入的参数字段（如 `toolSummary`）在调用到达 DSH 之前被剥掉。

## 测试

```bash
npm test          # 离线：单元、fake-agy 适配器、存储、真实 Cordis + LlmRuntime 集成
npm run test:live # 可选的真机端到端，对本机已登录的 `agy` 运行（消耗额度）
```

离线套件在临时状态目录里拉起一个假的 `agy`（`test/fixtures/fake-agy.mjs`），并把 `AGY_BIN` 钉到它上面，因此任何测试都碰不到真实二进制与 `~/.gemini`。

## 许可证

[MIT](./LICENSE) © weijiafu14，fork 改动 © GowayLee。
