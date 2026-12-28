# 小模型工坊 DSH 插件

此 bundle 注册四个 Host 工具，让 DSH 模型可以发现并操作本地小模型栈：

| 工具 | 作用 |
|---|---|
| `smf_experts` | 列出底座端点、专家、路由条件，以及训练/适配器就绪状态。 |
| `smf_route` | 只预览确定性路由，不调用模型。 |
| `smf_call` | 路由、调用已配置的本地 OpenAI 兼容端点、校验响应并记录哈希轨迹。 |
| `smf_train` | 生成确定性数据与训练计划；`run:true` 异步启动工作区声明的训练器，成功后锁定适配器。 |

默认工作区是本包的 `examples/`，其中三个专家都只用提示，因此可以离线列目录和路由，但 `smf_train` 会返回 `TRAINING_NOT_CONFIGURED`。要切换工作区，可在 DSH profile 的 patch 层覆盖 `tool-small-model-foundry` 行的 `config.workspace` 为绝对路径，然后重新加载 profile：

```yaml
- id: tool-small-model-foundry
  config:
    workspace: /absolute/path/to/your/workspace
```

[`examples/lora-workspace/`](../examples/lora-workspace) 提供一个可查看训练计划的 LoRA 模板；适配器和外部训练器有意未附带。真正的 PEFT 配方使用独立 Python 脚本，因为它保存多文件适配器目录并进行自己的留出评测，详见[训练](TRAINING.md)与[评测](EVALUATION.md)。

## 何时交给小模型

工具描述已经写明委托边界：用户明确要求本地小模型，或任务匹配专家的 `when` 条件时使用 `smf_call`。`smf_route` 只回答“该由哪个专家处理”，不判断是否应该委托；宿主模型仍是委托方，委托之后路由器保持确定性。

在 DSH 中安装/启用此 bundle 后，用新会话或重新加载工具的新轮次确认 `smf_experts`、`smf_route`、`smf_call`、`smf_train` 出现在可见工具目录。`smf_call` 要求工作区指定的模型服务正在运行；`smf_experts` 和 `smf_route` 可离线使用，并会把宿主取消信号转给进行中的 HTTP 请求。

## 本地训练

带 `training` 块和 LoRA 适配器的专家可通过 `smf_train` 训练。不传 `run:true` 时只写数据切分并返回精确 argv 计划；`run:true` 时异步执行已配置的训练器，不经过 shell，并把宿主取消信号转给子进程。成功后检查声明的适配器文件非空并写入 SHA-256 锁。训练可能需要数分钟到数小时；先查看计划，确认训练器和底座文件在本地可用。

路由和提示专家不需要权重。适配器文件必须由模型服务以 `expert.json` 声明的别名加载；本工具只校验本地文件摘要，不管理服务端加载或驱逐。真实 PEFT 训练目前通过 `training/support-code-lora/` 的 Python 脚本执行，而不是 `smf_train`；两个接口的产物形态不同。训练配方、数据来源、许可证与未发布权重的边界见包内 README、训练说明和评测记录。
