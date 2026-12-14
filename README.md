# Markdown 笔记 AI 检索汇总工具

对应题目四，作者胡育菲（学号 26029100124）。程序扫描本地 Markdown 笔记并用真实本地模型生成索引；查询时先做包含匹配，再让 `Qwen2.5-1.5B-Instruct` 只依据候选正文回答并列出引用。默认在 Python 进程内运行 Q4 ONNX 模型，不依赖云接口，也保留可选 Ollama 后端。

## 功能完成情况

| 题目要求 | 状态 | 实现位置 |
| --- | --- | --- |
| 参数指定目录，递归读取 `.md`、一级标题与正文，跳过空文件 | 已完成 | `storage.py` |
| 为每篇笔记生成一句话摘要和关键词，写入 `index.json` | 已完成 | `indexer.py`、`storage.py` |
| 缺少索引时自动生成，已有索引直接复用，`--rebuild` 强制重建 | 已完成 | `main.py` |
| 按标题、摘要、关键词做包含匹配并显示命中数量 | 已完成 | `search.py` |
| 将候选原文片段和“只能使用材料”的约束交给模型 | 已完成 | `rag.py` |
| 输出引用文件名；无候选时直接提示且不调用模型 | 已完成 | `main.py`、`rag.py` |
| 覆盖五类异常 | 已完成，见下 | 各模块统一转为可读中文提示 |

一次索引只在首次运行或 `--rebuild` 时调用模型。后续启动只读取 JSON；没有候选时也不会调用模型。

## 环境与安装

- Windows 10/11，Python 3.10 或更高，建议 8 GB 以上内存
- 默认模型为 `Qwen2.5-1.5B-Instruct` 的 Q4 ONNX 权重，约占 1.7 GB
- 依赖：`numpy`、`onnxruntime`、`tokenizers`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\download_model.py
```

下载脚本使用 `hf-mirror.com` 国内镜像并校验模型 SHA-256；权重位于 `.gitignore` 排除的 `models/`，不提交。

## 运行

在项目目录执行：

```powershell
# 首次运行：生成索引并查询
python main.py --notes-dir notes --rebuild --query 番茄工作法

# 再次查询：直接复用已有索引
python main.py --notes-dir notes --query 番茄工作法

# 不命中关键词：不会调用模型
python main.py --notes-dir notes --query 番茄钟

# 交互查询
python main.py --notes-dir notes
```

交互模式输入普通词语即可查询，`/rebuild` 重建索引，`/exit` 退出。可用参数：

| 参数 | 作用 |
| --- | --- |
| `--notes-dir` | 必填，笔记根目录；递归查找其中所有 `.md` |
| `--query` | 单次查询；省略时进入交互模式 |
| `--rebuild` | 忽略旧索引，重新调用模型 |
| `--index-file` | 修改 `index.json` 的保存位置 |
| `--model` | 临时修改模型名 |
| `--top-k` | 最多交给模型的候选数量，默认 5 |

`NOTE_RAG_BACKEND` 默认是 `onnx`，可改为 `ollama`；`NOTE_RAG_MODEL_DIR` 修改本地 ONNX 路径，`NOTE_RAG_TOP_K` 修改候选数。

15 项核心与 HTTP 协议测试使用固定回复，不依赖再次运行大模型：

```powershell
python -m unittest discover -s tests -v
```

## 示例输出

真实 `Qwen2.5-1.5B-Instruct Q4 ONNX` 首次运行输出：

```text
已复用索引：...\notes\data\index.json（3 篇笔记）
命中候选：1 篇
候选笔记：番茄工作法.md
正在让模型依据候选材料整合答案...

回答：一次番茄钟通常持续 25 分钟，中间不做与任务无关的事。
引用笔记：番茄工作法.md
```

若查询索引中不存在的“拖延症”，程序会在加载或调用模型前输出“命中候选：0 篇”和“未找到：笔记中没有相关内容（未调用模型）”。

## 索引结构

默认索引保存在 `<notes-dir>/data/index.json`，UTF-8 编码：

```json
{
  "version": 1,
  "entries": [
    {
      "filename": "番茄工作法.md",
      "title": "番茄工作法",
      "summary": "番茄工作法是一种将任务拆分成专注时段的管理方法，每次持续25分钟。",
      "keywords": ["番茄钟", "专注时段", "目标设定"]
    }
  ]
}
```

`version` 用于拒绝旧版或不兼容的索引；`entries` 中每个对象是一篇笔记：`filename` 是相对笔记目录的路径（也会显示为引用），`title` 是首个一级标题，`summary` 是模型生成的一句话摘要，`keywords` 是模型生成的检索词。索引先写临时文件再替换，避免中途失败留下半写文件。

## 目录与职责

```text
main.py          命令行参数、流程调度、交互模式与结果展示
config.py        模型、服务地址、超时、候选数等设置
local_llm.py     ONNX 模型加载、ChatML 提示和贪心生成
backend.py       统一选择 ONNX 或 Ollama 客户端
scripts/         国内镜像模型下载与校验脚本
llm_client.py    Ollama /api/chat 请求、超时和协议解析
storage.py       Markdown 读取、索引校验和原子保存
indexer.py       摘要提示词、摘要 JSON 解析与索引构建
search.py        包含匹配、候选排序和原文片段截取
rag.py           材料拼接、约束提示词、回答与来源解析
notes/           可直接用于演示的 Markdown 笔记
tests/           核心规则与 HTTP 请求测试
docs/images/      报告使用的流程图和运行截图
```

## 异常处理

| 情况 | 行为 |
| --- | --- |
| 笔记目录不存在、参数指向文件、笔记不是 UTF-8 | 指出具体路径并结束当前操作，不显示堆栈 |
| 查询为空或候选数不合法 | 提示重新输入或说明参数范围 |
| Ollama 未启动、HTTP 错误、地址错误 | 提示运行 `ollama serve` 并检查 HTTP 状态，不生成残缺索引 |
| 连接或读取模型超时 | 给出超时秒数及调整方法 |
| 摘要缺字段、回答缺 `SOURCES`、引用编号越界 | 判定回复不合格并说明原因，不把错误内容当作有效结果 |
| 索引 JSON 损坏、版本过期 | 提示使用 `--rebuild`，不会静默忽略全部笔记 |

交互模式下单次失败只显示提示，程序可继续输入；单次命令模式返回退出码 2，便于脚本判断。

## 设计边界

本项目的“检索”是题目要求的字面包含匹配，不做分词、同义词扩展或向量检索。因此“番茄工作法”能命中，而索引中不存在的“拖延症”不会被语义联想为相关笔记。候选按标题、摘要、关键词的命中次数排序，再按文件路径稳定排序；发给模型的只是相关段落附近的有界片段，并非整篇长文。

## AI 使用说明

本项目的需求分析、编码、测试与文档编写使用了 AI 编程助手，详细记录见报告“AI 辅助开发说明”。模型输出始终经过本地格式和来源编号校验；项目代码不包含密钥或个人笔记。

公开仓库：https://github.com/UserF090807/markdown-note-rag-python-course
作者：胡育菲　　完成日期：2026-12-14
