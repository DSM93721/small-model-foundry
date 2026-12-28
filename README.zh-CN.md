# Small Model Foundry · 小模型工坊

**一个本地共享底座，多个轻量专家，一条大模型可审计的确定性路由。**

[English](README.md) · [设计](docs/DESIGN.md) · [结构与 CLI](docs/SCHEMAS.md) · [训练](docs/TRAINING.md) · [评测](docs/EVALUATION.md) · [验证](docs/VERIFICATION.md)

`smf` 是一个零运行时依赖的 Node.js 工具，面向希望**让大模型训练并调用本地小模型专家，同时不复制多个底座、也不把路由交给另一个模型**的智能体。它把四件事拆开：

1. **共享底座**：一个 OpenAI 兼容端点、一套基座权重。
2. **轻量专家**：提示适配器或 LoRA 适配器，带显式输出结构和预算。
3. **确定性路由**：显式 id、条件匹配、唯一最高优先级、配置好的回退；并列冲突直接报错，不静默猜。
4. **可审计证据**：与记录顺序无关的确定性数据切分、可检查的训练 argv、适配器 SHA-256 锁、类型化失败、默认只存哈希的调用轨迹，以及四模式对照评测。

它提供 CLI 和可选的 MCP stdio 服务（`smf_route`、`smf_call`），让大模型通过结构化工具调用操作这套本地小模型栈。

## 状态

- **版本：** 0.1.0，MIT，无 npm 运行时依赖。
- **测试：** `node --test` 52 项全部通过。
- **真实推理：** 在 CPU 上使用 `Qwen2.5-0.5B-Instruct` Q4_K_M 与 `llama.cpp b13368` 验证。一次路由后的工单分类调用 6.2 秒返回了通过结构校验的 JSON，服务端报告 126 tokens。
- **真实训练边界：** 工具可准备数据集、生成并执行训练计划、锁定适配器，并调用已锁定的 LoRA 别名。维护者环境的 `llama.cpp` 发布包不含 `llama-finetune-lora`，因此**本机没有执行真实梯度训练**；训练命令执行路径用确定性测试训练器验证。见[训练说明](docs/TRAINING.md)。
- **评测范围：** 12 个合成任务、一个 0.5B 模型、一个运行时、一次运行。结果是描述性冒烟证据，不是普遍优越性声明。

## 与 dsh-superop 分开

这是一个**新的独立仓库和工具**，不修改、不依赖 `dsh-superop`、DeepSeek Harness 或任何智能体框架。`dsh-superop` 继续承担确定性推理/审计工具面；本项目负责本地小模型生命周期：专家描述、路由、训练配方、适配器锁、评测和 MCP 接入。

## 安装与第一次调用

要求：Node.js 20.11+，以及任意本地 OpenAI 兼容 `/v1` Chat Completions 服务。不需要 `npm install`。

```sh
git clone https://github.com/DSM93721/small-model-foundry.git
cd small-model-foundry
node --test
node bin/smf.mjs validate --root examples
```

启动一个小模型服务。已验证配置使用 [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)：

```sh
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 11535 -c 1024 -t 4 --parallel 1
```

通过路由器路由并调用：

```sh
node bin/smf.mjs call --root examples \
  --intent ticket.triage \
  --input "The app crashes every time I open payroll and blocks the team." \
  --endpoint http://127.0.0.1:11535/v1
```

输出包含路由、所用专家与模型、解析后的 JSON、token 用量和耗时。`--raw` 只打印生成文本。使用 Ollama 时，导入 GGUF，将 `examples/foundry.json` 的底座改为 `qwen2.5:0.5b` 与 `http://127.0.0.1:11434/v1`，再运行同一命令。`npm link` 后可把命令简写为 `smf`。

## 请求怎样路由

```text
显式 expert id
  > 所有条件都匹配的规则
  > 匹配规则中唯一的最高 priority
  > 配置的 fallback：reject | base | expert id
```

规则由可选条件做合取：`intents`（归一化后精确匹配）、`anyTags`、`allTags`、`anyKeywords`、`allKeywords`。比较前做 NFKC、去首尾空白、转小写；关键词是字面子串，不做语义推断。路由器不使用 LLM 裁判、向量、随机数、时钟或目录顺序。

如果多个专家并列最高优先级，调用失败并返回 `ROUTE_AMBIGUOUS`，没有“第一个目录赢”的捷径。`node bin/smf.mjs route --root examples --intent ticket.triage --input "..."` 不调用模型，只返回路由和逐专家匹配诊断。

路由本身是确定性的；模型输出不承诺在不同服务、硬件或量化间逐位相同。运行时会发送 temperature 0、top-p 1 和固定 seed，并记录实际请求。

## 专家是一份声明式契约

完整结构见 [`examples/`](examples) 与 [结构与 CLI](docs/SCHEMAS.md)。每个专家是 `experts/<id>/expert.json`，声明：

- 路由条件与 priority；
- `prompt` 或 `lora` 适配器；
- system、只允许 `{{input}}` 的 userTemplate；
- JSON 响应契约与严格/单代码围栏提取；
- 解码参数和输出长度上限；
- 可选的数据集与训练参数。

示例含三个共享同一 0.5B 底座的提示专家：工单分类、发票抽取、回复草拟。 [`examples/lora-workspace/`](examples/lora-workspace) 是故意未完成的 LoRA 模板；训练并锁定适配器之前，`validate` 会报告缺少适配器。

正常调用要么得到一个严格 JSON 值，要么返回 `MODEL_JSON_NOT_FOUND` / `OUTPUT_SCHEMA_MISMATCH`。除非专家显式设置 `extract: "fence"`，夹带说明文字的 JSON 会被拒绝。运行时不自动重试；API key 只从环境变量读取，不写入专家描述。

## 通过 MCP 交给大模型操作

`node bin/smf.mjs mcp --root <workspace>` 在 stdio 上使用逐行 JSON-RPC，只暴露两个工具：`smf_route`（不推理，仅看路由）与 `smf_call`（路由、调用、校验并返回路由与用量）。

```json
{
  "mcpServers": {
    "small-model-foundry": {
      "command": "node",
      "args": ["<repo>/bin/smf.mjs", "mcp", "--root", "<workspace>"]
    }
  }
}
```

服务按到达顺序串行调用，每个进程读取一次工作区，默认轨迹不保留原始内容。信任边界见[设计](docs/DESIGN.md)。

## 训练适配器

训练对象是**共享底座上的适配器**，不是新的完整基座模型。

```sh
node bin/smf.mjs dataset sentiment-lora --root examples/lora-workspace
node bin/smf.mjs train sentiment-lora --root examples/lora-workspace \
  --base-model <path/to/base.gguf>
node bin/smf.mjs train sentiment-lora --root examples/lora-workspace \
  --base-model <path/to/base.gguf> --run
```

不加 `--run` 时，`train` 只打印完整 argv 计划，并写出确定性的训练/验证切分。加 `--run` 后，它不经 shell 直接执行 argv 数组，要求在声明位置产生非空适配器，并写入 `<adapter>.lock.json`（SHA-256 与字节数）。已存在适配器时必须显式 `--overwrite`。

默认计划面向 llama.cpp 的可选训练示例 `llama-finetune-lora`；专家也可以用 `training.command` 与 `{baseModel}`、`{trainFile}`、`{output}` 等占位符指定任意训练器。未知占位符在启动前报错。训练器不是随本项目分发的软件。

单独训练的适配器用 `smf adapter lock <id>` 锁定，再生成 Ollama Modelfile：

```sh
node bin/smf.mjs adapter modelfile sentiment-lora --root examples/lora-workspace --out Modelfile
ollama create smf-sentiment -f Modelfile
```

调用时会检查适配器哈希；模型服务必须已经以 `expert.adapter.servedModel` 的名字、基于同一底座加载它。本项目不接管模型加载、驱逐或服务端 LoRA 缩放。详见[训练说明](docs/TRAINING.md)。

## 先对照，再下结论

```sh
node bin/smf.mjs eval examples/cases.json --root examples \
  --modes routed,base,target --endpoint http://127.0.0.1:11535/v1 \
  --out benchmark.json
```

- **routed**：生产路由与选中的专家；
- **base**：不加专家提示的通用底座；
- **target**：绕过路由直接使用标注专家（路由上限）；
- **prompt**：用标注专家的提示但忽略 LoRA（底座权重）。

评测报告逐案例给出是否通过、错误、路由标注正确数、错误码、耗时与 token 用量。JSON 用递归子集匹配（数组严格逐项）、显式子串检查和“非空内容”保底。记录结果与边界见[评测](docs/EVALUATION.md)。

<!-- EVAL_SUMMARY_ZH_START -->
**已记录冒烟结果：** 12 个合成任务中，`routed` 通过 4/12（33.33%），`target` 也是 4/12；通用 `base` 为 0/12。12 个路由标注全部正确。一次路由调用因结构校验失败而未通过。路由相对标注专家没有产生损失，专家提示与结构契约带来了更多可用 JSON，但 0.5B 模型本身仍漏掉多数任务期望。逐例证据与解读见[评测](docs/EVALUATION.md)。
<!-- EVAL_SUMMARY_ZH_END -->

## 隐私与安全检查

`node bin/smf.mjs audit .` 扫描文本中的凭证样式、个人主目录路径和邮箱，只报告文件、模式、行号。仓库不附带模型权重、适配器、API key、用户数据或会话标识。轨迹默认只保存内容哈希，`.smf/` 被 Git 忽略。所有文档命令都使用占位路径。

工作区和训练命令属于受信任的本地配置；模型输出是不可信输入。本项目不是隔离恶意描述或恶意模型服务的沙箱。不得弱化模糊路由报错、适配器哈希校验、JSON 严格性或隐私扫描等不变量，详见[贡献指南](CONTRIBUTING.md)。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `bin/smf.mjs`、`src/` | CLI、路由器、运行时、结构校验、数据/训练、评测、MCP、隐私 |
| `examples/` | 三个共享底座的提示专家、12 个评测案例、LoRA 训练模板 |
| `test/` | 52 项零依赖测试，含对抗性路由与失败路径 |
| `docs/` | 设计、结构、训练与证据边界、评测、验证 |
| `benchmarks/` | 真实 0.5B 模型在合成任务上的冒烟评测记录 |
| `.github/workflows/test.yml` | Linux、Windows、macOS 上 Node 20/22 测试 |

## 边界

- 每个工作区一个端点、一个底座模型。多个 LoRA 别名能否同时驻留由模型服务决定，本项目不管理常驻内存。
- 路由条件是显式标签/关键词，不是语义理解。含糊请求必须由调用方标注或被拒绝。
- 训练依赖外部训练器。产出了训练计划不等于适配器提升了效果，必须以四模式评测检查。
- 评测是一个小型合成冒烟实验，不代表通用模型质量、净成本或相对其他路由器的优越性。
- 本仓库不含任何真实训练权重或适配器。发布训练好的适配器是另一道独立闸门：核验底座与数据许可证、保留干净数据来源、给出适配器哈希与留出评测，并对实际训练文件做隐私审查。LoRA 文件不会因为扫描文件名就变成“隐私安全”，权重也不应提交进 Git。详见[训练说明](docs/TRAINING.md#publishing-trained-weights-and-adapters)。
- 本次直接测试环境是 Windows 上的 Node 26.15.0；CI 矩阵覆盖 Linux、Windows、macOS 与 Node 20/22。测试使用 `import.meta.dirname`，要求 Node 20.11 或更新版本。

## 许可证

MIT，见 [LICENSE](LICENSE)。模型权重与训练器保留各自许可证，不随本仓库分发。
