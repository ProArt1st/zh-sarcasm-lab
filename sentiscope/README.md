# SentiScope · 情感分析对照台

在同一段中文文本上同时运行 **SnowNLP** 与 **BERT-base-chinese**，并排对照它们的判断、置信度、逐句分歧与基准指标。

> 开箱即用：不装任何第三方依赖也能启动，界面与流程完整可用（内置离线基线）。
> 装好依赖并准备 BERT 权重后，同一个页面自动切换为真实推理，前端无需改动。

![单句分析](docs/preview-single.png)

## 快速开始

要求 Python 3.10+（与本仓库保持一致）。

```bash
cd sentiscope
python server.py
```

打开 <http://127.0.0.1:8770>。Windows 也可以双击 `start.bat`：它会自动查找 Python、启动服务并打开浏览器；如果服务已经在运行，则只打开页面。

启动参数：

```bash
python server.py --port 8771      # 换端口（端口占用时会自动顺延）
python server.py --open           # 启动后自动打开浏览器
python server.py --preload        # 启动时预加载真实模型
python server.py --demo           # 强制离线演示模式
python server.py --benchmark      # 启动前跑一次基准并打印指标
```

## 功能

| 视图 | 内容 |
| --- | --- |
| **单句分析** | 双模型概率、极性标签、环形仪表、置信度、耗时、命中词；0–100 分歧标尺；逐句对照表，可只看分歧；历史记录；`Ctrl/⌘ + Enter` 快捷分析 |
| **批量对比** | 一行一条，最多 200 条；一致率、平均分歧、正向占比；Canvas 散点图；逐条结果表；CSV / JSON 导出 |
| **基准评测** | 46 条人工标注样本上一次跑完两个模型；Accuracy / Precision / Recall / F1 / Macro-F1；混淆矩阵；差距结论；按「仅分歧 / 各自错误」筛选；CSV 导出 |
| **接入指南** | 页面内三步接入真实模型；演示模式原因与边界写清楚，不把基线伪装成模型输出 |

<p>
  <img src="docs/preview-batch.png" width="49%" alt="批量对比" />
  <img src="docs/preview-bench.png" width="49%" alt="基准评测" />
</p>

深色模式：

![深色模式](docs/preview-dark.png)

## 为什么默认是「演示模式」

这个环境无法访问外网，`snownlp`、`torch`、`transformers` 和 Hugging Face 权重都装不上，所以项目内置了两条**离线基线**，用来把交互和对比流程完整跑通：

- SnowNLP 基线：情感词典累加 + 否定 / 程度副词修正，模拟「整段打分」；
- BERT 基线：分句 + 上下文规则（转折、反讽、反问），模拟「语境判断」。

它们**不是**真实模型输出，页面和 API 都会明确标注 `source: demo` 并显示黄色横幅。装好依赖后，两处都会自动切换为 `source: real`，横幅消失。请不要把演示分数当作模型结论引用。

## 接入真实模型

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 1. 准备 BERT 权重（关键）

`bert-base-chinese` 是**基座语言模型**，本身没有情感分类头，不能直接输出正/负面。需要先微调：

```bash
python scripts/train_bert.py \
  --dataset lansinuote/ChnSentiCorp \
  --output checkpoints/bert-base-chinese-chnsenticorp
```

脚本会接上二分类头，在 ChnSentiCorp 上训练，并保存 `config.json`、tokenizer 和 `label_map.json`。CPU 也能跑，但比较慢；调试时可先加 `--max-train 2000 --epochs 1` 跑通流程。

如果你已经有微调好的权重（本地目录或 HF 模型 ID），跳过训练，直接指定：

```bash
# Windows PowerShell
$env:SENTI_BERT_MODEL = "D:\models\my-bert-sentiment"
# 或临时
set SENTI_BERT_MODEL=D:\models\my-bert-sentiment

python server.py --preload
```

默认查找顺序：

1. 环境变量 `SENTI_BERT_MODEL`；
2. `checkpoints/bert-base-chinese-chnsenticorp/`；
3. `checkpoints/` 下任意含 `config.json` 的子目录（取最新）。

模型目录里的 `label_map.json` 优先级最高，例如：

```json
{ "0": "negative", "1": "positive" }
```

三分类可以写成 `{ "0": "negative", "1": "neutral", "2": "positive" }`；适配层会把中性概率折中到 0.5，统一成「正向概率」。

### 2. 启动

```bash
python server.py --preload
```

右上角状态会从「演示」变成「真实」，`GET /api/health` 中 `mode` 为 `live`。

### 3. 批量评测自己的数据

数据需要 `text` 与 `label` 两列（`label` 支持 positive/negative、1/0、正面/负面）：

```bash
python scripts/evaluate.py --data my_reviews.csv
python scripts/evaluate.py --data data/benchmark.jsonl --real-only
```

报告写入 `reports/eval-时间戳.json` 与 `.csv`，同时打印混淆矩阵和指标。

## 基准评测说明

内置基准共 **46 条**人工标注的二分类中文样本（23 正面 / 23 负面），覆盖酒店、电商、外卖、内容等场景，包含否定、双重否定、转折、反讽、隐式表达等困难样本。

- 判定阈值固定为 `0.5`，与页面展示的三段式标签（≤0.4 负面、0.4–0.6 中性、≥0.6 正面）不同；表格里的 ✓/✕ 一律按 0.5 判定。
- 演示模式下会看到类似 **89.1% vs 91.3%** 的数字，这只说明评测流程通畅，**不代表真实 SnowNLP / BERT 的性能**。
- 真实模型的结果取决于权重、领域和阈值；46 条样本也不足以做统计显著性结论，接入自己的数据更可靠。

## API

所有接口返回 UTF-8 JSON；错误返回 HTTP 4xx/5xx 与 `{"error": "..."}`。

### `GET /api/health`

```json
{
  "mode": "demo",
  "models": [
    {
      "id": "snownlp",
      "name": "SnowNLP",
      "available": false,
      "source": "demo",
      "version": "offline-baseline",
      "hint": "pip install snownlp"
    }
  ],
  "bert_target": null
}
```

### `POST /api/analyze`

```bash
curl -X POST http://127.0.0.1:8770/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"这家店环境很好，服务也特别贴心。","segment":true}'
```

返回 `models.snownlp` / `models.bert`（`score` 为 0–1 的正向概率）、`agreement`、`sentences`、`mode`、`elapsed_ms`。

### `POST /api/batch`

```bash
curl -X POST http://127.0.0.1:8770/api/batch \
  -H "Content-Type: application/json" \
  -d '{"texts":["很好，下次还来","太差了，不会再买"]}'
```

最多 200 条，返回逐条分数、一致率、平均分歧与正向占比。批量页的一致率按三档标签（正面 / 中性 / 负面）比较；基准评测页则按 0.5 二分类阈值计算。

### `GET /api/benchmark?force=1`

返回 46 条样本的逐条判定、两个模型的指标与混淆矩阵；`force=1` 跳过 120 秒缓存。

## 项目结构

```
sentiscope/
├── server.py                  # 零依赖 HTTP 服务 + API + 静态资源
├── start.bat                  # Windows 启动脚本
├── requirements.txt
├── models/
│   ├── adapters.py            # 真实 SnowNLP / BERT 适配、自动降级、健康检查
│   ├── demo.py                # 离线基线（词典 / 分句上下文）
│   ├── lexicon.py             # 演示词典、否定/程度/反讽线索
│   └── metrics.py             # 二分类指标与混淆矩阵
├── static/
│   ├── index.html             # 单页界面
│   ├── styles.css             # 设计系统、深色模式、响应式
│   ├── app.js                 # 视图、图表、导出、历史
│   └── favicon.svg
├── data/
│   ├── samples.json           # 页面示例
│   └── benchmark.jsonl        # 46 条标注基准
├── scripts/
│   ├── train_bert.py          # bert-base-chinese 微调
│   └── evaluate.py            # 批量对比 + 报告导出
└── docs/                      # 界面截图
```

## 设计说明

- **无构建步骤**：原生 HTML/CSS/JS，后端仅标准库，`python server.py` 即用；不依赖 CDN，断网也能打开。
- **双色语义**：SnowNLP 蓝、BERT 紫用于「模型身份」；绿 / 红 / 灰用于「情感极性」，避免把模型身份和结论混为一谈。
- **对比优先**：单句页先给结论条与分歧指数，再给双卡和 0–100 标尺，最后下钻到逐句；批量页用散点图看整体偏移，基准页用混淆矩阵看错误类型。
- **可解释但不假装**：词典/规则基线会给出命中词和线索；真实 BERT 不提供词级证据时，界面明确写「按整段语境判断」，不编造注意力权重。
- **可恢复**：真实推理失败自动回退基线并在卡片上提示原因；模型未就绪不影响页面使用。
- **响应式**：≤1024px 单列、≤860px 导航重排、≤620px 紧凑排版；尊重 `prefers-reduced-motion`。

## 常见问题

**端口被占用？** 服务会自动尝试后续端口，终端会打印实际地址。

**下载模型失败 / 没有外网？** 在有网机器上训练或下载权重，把整个目录拷过来，设置 `SENTI_BERT_MODEL` 指向它。国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com`。

**BERT 报「无法识别正面类别」？** 模型卡片的标签不是常见命名。在权重目录放一个 `label_map.json` 显式声明。

**显存/内存不够？** 降低 `SENTI_BERT_BATCH`（默认 16）和 `SENTI_BERT_MAX_LEN`（默认 256）；也可以用 `set SENTI_DEVICE=cpu` 强制 CPU。

**为什么单句页偶尔没有逐句表？** 文本只有一句，或关闭了「逐句对比」；逐句表只在 ≥2 句时出现。

**能商用吗？** 代码可自由修改使用；项目未附带正式许可证，商用前请自行补充并确认 SnowNLP、BERT 权重与数据集的许可（ChnSentiCorp 仅建议用于研究/演示）。

## 已知限制

- 演示模式是规则基线，不要用于任何真实结论。
- SnowNLP 的情感模型主要来自电商评论，跨领域（新闻、影评、客服工单）会有明显偏差。
- 反讽、隐式情感、长文本转折仍是难点；BERT 也不能保证全对。
- 基准只有 46 条，适合做流程验证与错误分析，不适合当排行榜。
- 当前只做二分类 + 中性带；多标签、细粒度情绪（愤怒/失望/惊喜）未覆盖。
