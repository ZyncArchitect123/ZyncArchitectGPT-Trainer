# ZyncArchitect GPT 训练器

[English](README.md) | [简体中文](README.zh-CN.md)

一个从零训练小型聊天模型的桌面工具。图形界面整合数据下载、模型训练、对话推理全流程。

## 安装

```bash
pip install torch tokenizers huggingface_hub datasets
```

GPU 用户安装 CUDA 版 PyTorch：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

## GPU 加速

GPU 训练**仅在从源码运行时可用**。打包好的可执行文件
（`ZyncArchitect-Trainer-*.exe` / `.tar.gz`）内置的是 CPU 版 PyTorch，
界面里的「使用 GPU」开关会处于灰色不可选状态。

要用 NVIDIA GPU 训练：

1. 安装 Python 3.10–3.12
2. 安装 CUDA 版 PyTorch：
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
3. 安装其余依赖：
   ```bash
   pip install tokenizers huggingface_hub datasets
   ```
4. 从源码运行：
   ```bash
   python main.py
   ```

此时「使用 GPU」开关会变为可选，训练会启用 CUDA 和 FP16 混合精度。
## 使用方法

### 启动

```bash
python main.py
```

### 第一步：准备数据

三种方式任选：

- 主菜单点「下载训练数据」，输入关键词（如 `conversation`、`chat`、`dialogue`），选中数据集后点「下载并转换」。程序会自动识别常见字段格式并转换成训练格式。
- 自己准备 `.txt` 文件，每两行一组：第一行用户输入，第二行模型回复。
- 直接使用已有 txt 文件。

数据格式示例：

```
Hi!
hello, how can I help you?

What is your name?
my name is guppy.
```

### 第二步：训练

1. 点「开始训练」
2. 选择训练数据文件和模型保存路径（默认 `model.pt`）
3. GPU 开关默认开启（有 NVIDIA 显卡时）
4. 高级参数新手保持默认
5. 点「开始训练」，日志实时滚动

训练完成后模型自动保存。

### 第三步：聊天

1. 回主菜单点「聊天」
2. 选择 `model.pt`，点「加载」
3. 输入内容，回车发送
4. 可调节温度和 top_k 控制回复风格

## 实现方法

### 数据处理

训练数据按「两行一组」解析，文本做小写化、缩写展开、标点拆分归一化。分词器使用 WordLevel 单词级分词（非字符级），词表从训练数据中按词频统计生成，低于阈值的低频词被过滤。

### 模型

6 层 Transformer Decoder，默认 384 维、6 个注意力头、1536 维前馈，约 11~19M 参数。结构包含多头因果自注意力、前馈网络、残差连接、LayerNorm、token 嵌入与可学习位置嵌入。

### 训练

自回归语言建模，预测下一个 token。只在 assistant 输出部分计算交叉熵，用户输入部分被 mask。使用 AdamW 优化器、梯度裁剪、warmup + cosine 学习率调度、梯度累积（适配小显存）、FP16 混合精度（GPU）。按验证集 loss 早停，自动保存最佳权重。

### 推理

加载 checkpoint 后重建分词器和模型，从 `<|user|>` 标记开始逐 token 生成，遇到 `<|assistant|>` 后开始输出回复，遇到 `</s>` 停止。支持温度采样、top_k 截断和 repetition penalty。

## 文件说明

| 文件 | 说明 |
|---|---|
| `gui.py` | 主程序，单文件 |
| `training_data.txt` | 默认训练数据 |
| `model.pt` | 默认模型文件 |

## 能力边界

能学会训练数据的说话风格，对见过的问法给出合理回复。不能回答训练数据外的事实性问题，不支持多轮上下文。这是教学项目，目标是理解 Transformer 的每个环节，不是替代生产级大模型。
