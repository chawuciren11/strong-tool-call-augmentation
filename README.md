# Strong Tool Call Augmentation

使用 v2.4 prompt，将已有 coding-agent 轨迹中工具调用前的分析扩写成更完整的自然语言。保留原轨迹口吻，不强制 We 或 Let's 收尾；严格区分历史观察与尚未执行的当前动作。

工具只读取轨迹、请求模型并保存结果，**不会执行轨迹中的命令**。不包含 Slurm、模型部署、权重、真实数据或可视化网站。

## 安装

Python 3.10+，运行时仅依赖标准库。

```bash
git clone https://github.com/chawuciren11/strong-tool-call-augmentation.git
cd strong-tool-call-augmentation
python -m pip install .
```

也可直接在仓库根目录使用 `python -m strong_tool_call`，无需安装。私有仓库需要先获得访问权限。

## 快速开始

先准备一个可访问的 OpenAI 兼容聊天接口。`--model` 是服务中的模型 ID，不是本地权重路径。模型加载、上下文长度、GPU 和服务端并发由服务提供方配置。

```bash
# 本地无鉴权服务不需要设置；远程服务设置自己的 key。
export OPENAI_API_KEY='your-api-key'

# 检查输入，不发推理请求。
strong-tool-call check-input --input-dir examples

# examples/demo.json 是虚构样例，不包含真实仓库数据。
strong-tool-call generate \
  --input-dir examples \
  --out runs/demo \
  --base-url http://127.0.0.1:8000/v1 \
  --model your-served-model \
  --backend generic

# 汇总成功的「描述 + 工具调用 + 原始返回」为 JSONL。
strong-tool-call export --run runs/demo --out exports/demo.jsonl
```

运行目录和导出文件必须是新路径，避免覆盖旧结果。API key 仅从环境变量读取并放入 HTTP 请求头，不写入配置或请求快照；`--api-key-env MY_KEY` 可更换变量名。

## 数据路径与输入格式

`--input-dir` 指向每条轨迹一个 JSON 的目录。不指定 `--samples` 时读取该目录第一层所有 `*.json`，不递归；目录里不要混放 manifest 等非轨迹 JSON。也可指定：

```bash
strong-tool-call generate \
  --input-dir /path/to/trajectories --samples traj_a traj_b \
  --out runs/experiment-01 \
  --base-url http://127.0.0.1:8000/v1 --model inkling-2-mini --backend inkling
```

此时读取 `traj_a.json` 和 `traj_b.json`。输入文件不被修改。

最小格式（完整示例见 [examples/demo.json](examples/demo.json)）：

```json
{
  "instance_id": "demo-task",
  "messages": [
    {"role": "user", "content": "Investigate label normalization."},
    {"role": "assistant", "parts": [
      {"type": "text", "text": "Let me inspect the implementation."},
      {"type": "python", "text": "{\"name\":\"bash\",\"arguments\":{\"command\":\"cat labels.py\"}}"}
    ]},
    {"role": "tool", "content": "<returncode>0</returncode>\n<output>recorded output</output>"}
  ]
}
```

- `parts` 中 `text` 保存原分析，`python` 保存工具调用 JSON 字符串；名称沿用原数据格式，不代表工具一定执行 Python。
- 支持 `system/user/assistant/tool` 消息；返回也可以使用 `user` role。当前筛选依赖返回中的 `<returncode>` 标记。
- 每个增强回合只支持一个有效调用。失败返回、明显错误诊断、无返回或格式不合格的调用会跳过；这不等于严格的任务成功判断。
- 当前结果只用于筛选和导出对照，不会进入该步的模型输入。后续步骤继续使用原始历史，不串入此前生成的增强文字。
- 可选 `n_toolcalls` 按 assistant 回合数计数，包括格式异常回合。

部分 NanoSWE 评测 JSON 使用 `<|python_start|>...<|python_end|>` 与 `extra.actions`，可转换：

```bash
strong-tool-call convert-eval --source original.traj.json --out inputs/converted.json
```

这不是任意 traj/Parquet 的通用转换器；不支持的格式应先适配为上述结构。

## 模型接口与参数

| 参数 | 默认值 / 含义 |
|---|---|
| `--backend` | `generic`；也支持 `inkling`、`qwen` |
| `--concurrency` | `3`，同时处理的轨迹数；单条轨迹内顺序请求 |
| `--max-tokens` | `8192`，每次最大输出 tokens |
| `--request-timeout` | `360` 秒，请求截止时限 |
| `--trajectory-budget` | `3600` 秒，每条轨迹累计请求耗时预算 |
| `--temperature` / `--top-p` / `--seed` | `0` / `1` / `1002` |
| `--response-format` | `json_schema`；可选 `json_object` 或 `none` |
| `--prompt` | 默认内置 v2.4 英文 prompt；可传入其他文本路径 |

`generic` 不发送 vLLM 专用参数；`inkling` 使用非思考模式及空 assistant continuation；`qwen` 关闭 thinking。后两者需要服务支持相应 chat-template 参数。若服务不支持 JSON schema 或 seed，可使用 `--response-format json_object` / `none` 和 `--seed none`；输出仍须符合要求的 JSON。

服务根地址填写到 `/v1`，不要追加 `/chat/completions`。自定义网关前缀也可用，如 `https://example.org/api/v1`。客户端直连，不自动读取 HTTP(S) 代理环境变量；需要代理时请使用可达的转发地址。

Inkling/Qwen 会按轨迹与 prompt 生成固定 cache salt，允许同一服务实例复用历史前缀；实际命中取决于服务配置、路由及缓存淘汰。原实验服务上下文为 131072 tokens；本工具不控制服务端上下文，也不自动裁剪超长历史。

## 输出与失败处理

```text
runs/experiment-01/
  config.json                  参数、版本和 prompt 哈希
  prompt.txt                   本次实际使用的 prompt
  summary.json                 整体完成情况
  traj_a/
    original.json              输入快照
    selection.json             各步筛选原因
    step_001.request.json       实际请求体，不含鉴权头
    step_001.response.json      原始响应及服务返回的 token 用量
    step_001.result.json        描述、状态、耗时、token 用量
    checkpoint.json            过程快照
    results.json               整条轨迹结果
```

不自动重试。格式错误或截断后继续下一步；超时、连接错误、401/403/429 或服务端错误停止该轨迹余下请求。`checkpoint.json` 仅用于记录，当前没有自动断点续跑。正常结束时即使部分生成失败也会写 `summary.json`，请检查其中的计数。

导出的 JSONL 仅包含成功的增强对，不会替换原始轨迹，也不是直接可用的训练 Parquet。当前工具返回带有 `tool_result_for_review_only` 标记，不能误作生成时已知的证据。结构校验通过不代表语义正确；v2.4 仍可能更换人称、遗漏背景或概括事实错误。

## 代码与验证

- `strong_tool_call/request.py`：v2.4 输入边界及模型适配。
- `runtime.py`：解析及筛选；`transport.py`：HTTP、鉴权和超时。
- `runner.py` / `cli.py`：运行和命令行；`export.py` / `convert.py`：导出和格式转换。
- `strong_tool_call/prompts/`：英文原文和中文对照。

```bash
python -m unittest discover -s tests -v
```

测试使用本机模拟 HTTP 服务，无需 GPU 或 API key，覆盖历史隔离、请求适配、超时、失败处理、凭据不落盘和 JSONL 导出。请求截止计时覆盖发送与读取；系统 DNS 解析若阻塞，返回可能超过设定时间。
