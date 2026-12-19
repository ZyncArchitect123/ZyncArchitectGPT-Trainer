import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import re
import sys
import math
import time
import random
import queue
import socket
import threading
import contextlib
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from functools import partial
from collections import Counter

# ============================================================
# 启动自检：打包后没有控制台，未捕获的异常会让程序"双击没反应"。
# 这里把崩溃信息写进日志文件并弹窗，避免静默退出、无从诊断。
# ============================================================
def _crash_log_path():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "ZyncArchitect-Trainer", "crash.log")


def _log_crash(exc_type, exc_value, exc_tb):
    path = _crash_log_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n===== %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
            traceback.print_exception(exc_type, exc_value, exc_tb, file=fh)
    except Exception:
        path = "(日志写入失败)"
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "启动失败",
            "程序遇到错误，无法正常启动：\n\n%s: %s\n\n详细信息已写入：\n%s"
            % (exc_type.__name__, exc_value, path),
        )
        root.destroy()
    except Exception:
        pass


sys.excepthook = _log_crash

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from tokenizers import Tokenizer, models, pre_tokenizers
    TORCH_OK = True
except Exception as e:
    # 打包环境可能抛 RuntimeError 之类（不只是 ImportError），
    # 一律降级处理，保证界面能起来并把原因显示出来。
    TORCH_OK = False
    IMPORT_ERROR = "%s: %s" % (type(e).__name__, e)

try:
    from huggingface_hub import HfApi
    HF_HUB_OK = True
except ImportError:
    HF_HUB_OK = False

try:
    from datasets import load_dataset
    try:
        # datasets>=2.14 才有这两个元数据接口，缺失时下面会退回默认名字
        from datasets import get_dataset_config_names, get_dataset_split_names
        DATASETS_META_OK = True
    except Exception:
        DATASETS_META_OK = False
    DATASETS_OK = True
except ImportError:
    DATASETS_META_OK = False
    DATASETS_OK = False


# ============================================================
# 翻译表
# ============================================================
TEXTS = {
    "zh": {
        "app_title": "ZyncArchitect GPT 训练器",
        "btn_lang": "English",
        "gpu_available": "可用",
        "gpu_unavailable": "不可用",
        "status_pytorch": "PyTorch: 已加载  |  GPU: {gpu}  |  当前设备: {device}",
        "status_pytorch_error": "PyTorch 未就绪: {err}",
        "btn_train": "开始训练",
        "btn_chat": "聊天",
        "btn_download": "下载训练数据",
        "btn_tutorial": "新手教程",
        "main_hint": "提示：首次使用请先看教程。训练和聊天都在本地运行，不会上传任何数据。",
        "btn_back": "返回",
        "err_title": "错误",
        "warning_title": "提示",
        "msg_pytorch_not_ready": "PyTorch 未就绪：\n{err}",
        "switch_lang_title": "Language / 语言",
        "switch_lang_msg": "切换到 {target}？\n\n切换语言后当前页面会被重置，未保存的输入、训练日志、聊天记录将丢失。\n是否继续？",

        "download_title": "下载训练数据",
        "btn_diag": "测试网络连接",
        "hf_not_installed": "huggingface_hub 未安装，无法搜索数据集。\n请运行：pip install huggingface_hub datasets",
        "download_warning": "如果搜索无结果或下载失败，请开启加速器/代理后重试。",
        "lbl_search_keyword": "搜索关键词:",
        "btn_search": "搜索",
        "frame_results": "搜索结果（按下载量排序）",
        "col_dataset_id": "数据集 ID",
        "col_downloads": "下载量",
        "col_likes": "喜欢",
        "lbl_save_as": "保存为:",
        "btn_browse": "浏览...",
        "btn_download_convert": "下载并转换",
        "msg_select_dataset": "请先在列表中选中一个数据集。",
        "msg_need_save_path": "请填写保存路径。",
        "search_start": "\n[search] 搜索: {q}",
        "search_requesting": "[search] 正在请求 Hugging Face...",
        "search_failed_header": "[search] 搜索失败",
        "search_error": "[search] 错误信息: {err}",
        "search_suggest": (
            "[search] 如果错误是超时或连接失败，请：\n"
            "  1) 开启加速器/代理后重试\n"
            "  2) 确认代理对 Python 进程生效（不是只对浏览器生效）\n"
            "  3) 点击右上角「测试网络连接」查看详细诊断"
        ),
        "search_no_result": "[search] 没有找到结果。",
        "search_found": "[search] 找到 {n} 个数据集",
        "diag_header": "\n=== 网络诊断 ===",
        "download_start": "\n[download] 开始下载 {id} ...",
        "download_failed_hint": (
            "[error] 请开启加速器/代理后重试。也可以换用体积更小的数据集，或换个关键词重新搜索。"
        ),

        "train_title": "训练模型",
        "frame_data_save": "数据与保存",
        "lbl_train_data": "训练数据:",
        "lbl_save_model": "保存为:",
        "chk_use_gpu": "使用 GPU 训练（如果可用）",
        "frame_advanced": "高级参数（新手保持默认即可）",
        "param_d_model": "模型维度",
        "param_n_heads": "注意力头数",
        "param_n_layers": "层数",
        "param_d_ff": "前馈维度",
        "param_max_seq_len": "最大序列长度",
        "param_min_word_freq": "词频阈值",
        "param_max_epochs": "最大轮数(0=自动)",
        "param_lr_scale": "学习率倍率",
        "btn_start_train": "开始训练",
        "btn_stop": "停止",
        "msg_data_not_exist": "训练数据文件不存在，请重新选择。",
        "msg_need_ckpt_path": "请填写模型保存路径。",
        "msg_param_numeric": "参数必须是数字，请检查高级参数。",
        "msg_d_model_div": "模型维度必须能被注意力头数整除。",

        "chat_title": "聊天",
        "frame_model": "模型",
        "lbl_model_file": "模型文件:",
        "btn_load": "加载",
        "status_not_loaded": "未加载模型",
        "status_loaded": "已加载: {name}  |  最佳 epoch={epoch}  |  {mname}={mval}  |  设备={dev}",
        "frame_gen_params": "生成参数",
        "lbl_temp": "温度:",
        "lbl_topk": "top_k:",
        "btn_send": "发送",
        "who_user": "你",
        "who_bot": "模型",
        "msg_model_not_exist": "模型文件不存在。",
        "msg_load_failed": "加载失败",

        "tutorial_title": "新手教程",
        "tutorial_content": """【第一步：准备训练数据】

有三种方式：
A. 自己准备：每两行一组，第一行是用户说的话，第二行是模型回复。例如：

Hi!
hello, how can I help you?

B. 用下载功能：点击主菜单「下载训练数据」，输入关键词（如 conversation、dialogue、chat），选中一个数据集，点击下载并转换。程序会自动识别常见字段格式（input/output、instruction/response、dialog 等）并转换成两行一组的格式。

如果搜索无结果或下载失败，请先点击右上角「测试网络连接」查看详细诊断。常见原因：
- 连接超时：开启加速器/代理，或确认 HF_ENDPOINT 指向 https://hf-mirror.com
- SSL 错误：检查系统时间，或关闭代理的 HTTPS 拦截
- 连接被拒绝：检查防火墙、公司网络策略
- list_datasets 参数不兼容：升级 huggingface_hub（pip install -U huggingface_hub）

C. 已有 txt 文件：直接在选择训练数据时选中即可。

数据量建议：至少 500 轮，1 万轮以上效果更好。句子尽量短，回复控制在 50 词以内。


【第二步：开始训练】

1. 点击「开始训练」。
2. 点击「浏览...」选择训练数据文件（默认 training_data.txt）。
3. 「保存为」默认 model.pt，可改。
4. GPU 开关默认已勾选（有 NVIDIA 显卡时）。没有 GPU 也能训练，只是慢一些。
5. 高级参数新手保持默认即可。想快速试跑可以把「最大轮数」填 2~3。
6. 点击「开始训练」，日志实时滚动。
7. 训练中可点「停止」，会在当前 step 结束后停止并保存最佳模型。


【第三步：聊天】

1. 回主菜单点「聊天」。
2. 点「浏览...」选择 model.pt，点「加载」。
3. 输入内容，回车发送。
4. 温度：越低回复越保守（0.2~0.4），越高越随机（0.7~1.0）。
   top_k：越低候选越少（5~10），越高候选越多（20~50）。
   默认 温度=0.40、top_k=10，适合大多数情况。


【常见问题】

Q: 训练提示「数据太少（<50 轮）」？
A: 数据文件太小，建议至少 500 轮。可以用下载功能搜索数据集。

Q: loss 是 NaN 或不下降？
A: 把「学习率倍率」改成 0.5 或 0.3。

Q: 搜索没结果或下载失败？
A: 先点「测试网络连接」查看诊断。如果 DNS 解析失败或连接超时，请开启加速器/代理。如果显示 list_datasets 参数不兼容，请升级 huggingface_hub。

Q: 提示「没有保存 vocab」？
A: 加载的是旧版模型。用当前程序重新训练一次即可。

Q: 没有 GPU 能训练吗？
A: 能。取消勾选「使用 GPU」即可，速度慢 5~10 倍。

Q: 显存不足？
A: 把「模型维度」改小（如 256），或「最大序列长度」改小（如 96）。


【文件说明】

- gui.py：本程序
- training_data.txt：默认训练数据
- model.pt：默认模型文件

祝你玩得开心！
""",
    },

    "en": {
        "app_title": "ZyncArchitect GPT Trainer",
        "btn_lang": "中文",
        "gpu_available": "Available",
        "gpu_unavailable": "Unavailable",
        "status_pytorch": "PyTorch: Loaded  |  GPU: {gpu}  |  Device: {device}",
        "status_pytorch_error": "PyTorch not ready: {err}",
        "btn_train": "Start Training",
        "btn_chat": "Chat",
        "btn_download": "Download Data",
        "btn_tutorial": "Tutorial",
        "main_hint": "Tip: Read the tutorial first. Training and chat run locally; nothing is uploaded.",
        "btn_back": "Back",
        "err_title": "Error",
        "warning_title": "Notice",
        "msg_pytorch_not_ready": "PyTorch not ready:\n{err}",
        "switch_lang_title": "Language / 语言",
        "switch_lang_msg": "Switch to {target}?\n\nThe current page will be reset. Any unsaved input, training log, or chat history on this page will be lost.\nContinue?",

        "download_title": "Download Training Data",
        "btn_diag": "Test Network",
        "hf_not_installed": "huggingface_hub is not installed.\nRun: pip install huggingface_hub datasets",
        "download_warning": "If search fails or download fails, enable a VPN/proxy and retry.",
        "lbl_search_keyword": "Search keyword:",
        "btn_search": "Search",
        "frame_results": "Results (sorted by downloads)",
        "col_dataset_id": "Dataset ID",
        "col_downloads": "Downloads",
        "col_likes": "Likes",
        "lbl_save_as": "Save as:",
        "btn_browse": "Browse...",
        "btn_download_convert": "Download & Convert",
        "msg_select_dataset": "Please select a dataset from the list first.",
        "msg_need_save_path": "Please enter a save path.",
        "search_start": "\n[search] Searching: {q}",
        "search_requesting": "[search] Requesting Hugging Face...",
        "search_failed_header": "[search] Search failed",
        "search_error": "[search] Error: {err}",
        "search_suggest": (
            "[search] If the error is timeout or connection failure:\n"
            "  1) Enable a VPN/proxy and retry\n"
            "  2) Make sure the proxy applies to the Python process (not just the browser)\n"
            "  3) Click \"Test Network\" (top-right) for detailed diagnostics"
        ),
        "search_no_result": "[search] No results found.",
        "search_found": "[search] Found {n} datasets",
        "diag_header": "\n=== Network Diagnosis ===",
        "download_start": "\n[download] Starting download of {id} ...",
        "download_failed_hint": (
            "[error] Enable a VPN/proxy and retry. Or try a smaller dataset, or a different keyword."
        ),

        "train_title": "Train Model",
        "frame_data_save": "Data & Save",
        "lbl_train_data": "Training data:",
        "lbl_save_model": "Save as:",
        "chk_use_gpu": "Use GPU (if available)",
        "frame_advanced": "Advanced (keep defaults if new)",
        "param_d_model": "Model dim",
        "param_n_heads": "Heads",
        "param_n_layers": "Layers",
        "param_d_ff": "FFN dim",
        "param_max_seq_len": "Max seq len",
        "param_min_word_freq": "Min word freq",
        "param_max_epochs": "Max epochs (0=auto)",
        "param_lr_scale": "LR scale",
        "btn_start_train": "Start Training",
        "btn_stop": "Stop",
        "msg_data_not_exist": "Training data file does not exist.",
        "msg_need_ckpt_path": "Please enter a model save path.",
        "msg_param_numeric": "Parameters must be numeric. Check advanced fields.",
        "msg_d_model_div": "Model dim must be divisible by number of heads.",

        "chat_title": "Chat",
        "frame_model": "Model",
        "lbl_model_file": "Model file:",
        "btn_load": "Load",
        "status_not_loaded": "No model loaded",
        "status_loaded": "Loaded: {name}  |  best epoch={epoch}  |  {mname}={mval}  |  device={dev}",
        "frame_gen_params": "Generation Params",
        "lbl_temp": "Temp:",
        "lbl_topk": "top_k:",
        "btn_send": "Send",
        "who_user": "You",
        "who_bot": "Model",
        "msg_model_not_exist": "Model file does not exist.",
        "msg_load_failed": "Load failed",

        "tutorial_title": "Tutorial",
        "tutorial_content": """[Step 1: Prepare training data]

Three options:
A. Write your own: two lines per pair — the first line is the user message, the second line is the model reply. For example:

Hi!
hello, how can I help you?

B. Use the download feature: click "Download Data" on the main menu, enter a keyword (e.g. conversation, dialogue, chat), pick a dataset, then click Download & Convert. The program auto-detects common field formats (input/output, instruction/response, dialog, etc.) and converts them to two-line pairs.

If search fails or download fails, click "Test Network" (top-right) for diagnostics. Common causes:
- Timeout: enable a VPN/proxy, or check that HF_ENDPOINT points to https://hf-mirror.com
- SSL error: check system time, or disable HTTPS interception in your proxy
- Connection refused: check firewall or company network policy
- list_datasets signature incompatible: upgrade huggingface_hub (pip install -U huggingface_hub)

C. Use an existing .txt file: just select it when choosing training data.

Data size: at least 500 pairs; 10,000+ is much better. Keep sentences short; replies under 50 words.


[Step 2: Start training]

1. Click "Start Training".
2. Click "Browse..." to choose the training data file (default training_data.txt).
3. "Save as" defaults to model.pt; you can change it.
4. GPU toggle is on by default (if you have an NVIDIA GPU). Training works without GPU, just slower.
5. Advanced parameters: keep defaults if new. To try a quick run, set "Max epochs" to 2~3.
6. Click "Start Training"; logs scroll in real time.
7. Click "Stop" during training; it will stop after the current step and save the best model.


[Step 3: Chat]

1. Back to main menu, click "Chat".
2. Click "Browse..." to choose model.pt, then click "Load".
3. Type and press Enter to send.
4. Temperature: lower is more conservative (0.2~0.4), higher is more random (0.7~1.0).
   top_k: lower means fewer candidates (5~10), higher means more (20~50).
   Defaults: temperature=0.40, top_k=10 — good for most cases.


[FAQ]

Q: Training says "data too small (<50 pairs)"?
A: The data file is too small. Use at least 500 pairs; use the download feature to find datasets.

Q: loss is NaN or not decreasing?
A: Set "LR scale" to 0.5 or 0.3.

Q: Search returns nothing or download fails?
A: Click "Test Network" for diagnostics. If DNS or connection times out, enable a VPN/proxy. If list_datasets signature is incompatible, upgrade huggingface_hub.

Q: "vocab not saved"?
A: You loaded an old-format model. Retrain with the current program.

Q: Can I train without a GPU?
A: Yes. Uncheck "Use GPU"; training will be 5~10x slower.

Q: Out of VRAM?
A: Reduce "Model dim" (e.g., 256) or "Max seq len" (e.g., 96).


[Files]

- gui.py: this program
- training_data.txt: default training data
- model.pt: default model file

Have fun!
""",
    },
}


# ============================================================
# 文本归一化
# ============================================================
CONTRACTIONS = {
    "what's": "what is", "it's": "it is", "that's": "that is",
    "i'm": "i am", "you're": "you are", "we're": "we are",
    "they're": "they are", "don't": "do not", "doesn't": "does not",
    "didn't": "did not", "can't": "can not", "won't": "will not",
    "i've": "i have", "you've": "you have", "i'll": "i will",
    "you'll": "you will", "i'd": "i would", "you'd": "you would",
}
SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>", "<|user|>", "<|assistant|>"]


def normalize(text: str) -> str:
    text = text.lower()
    for k, v in CONTRACTIONS.items():
        text = text.replace(k, v)
    tokens = re.findall(r"[a-z']+|\d+|[+\-*/=().,?%!]", text)
    out = []
    for t in tokens:
        if t.isdigit() and len(t) > 1:
            out.extend(list(t))
        else:
            out.append(t)
    return " ".join(out)


def postprocess(text: str) -> str:
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.,!?;:])(?=[a-zA-Z])", r"\1 ", text)
    return text.strip()


# ============================================================
# 模型
# ============================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = self.dropout(F.softmax(attn, dim=-1))
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.dropout(self.attn(self.ln1(x), mask))
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, max_len, d_model, n_heads, n_layers, d_ff, dropout):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device
        pos = torch.arange(T, device=device).unsqueeze(0)
        x = self.dropout(self.tok_emb(idx) + self.pos_emb(pos))
        mask = torch.tril(torch.ones(T, T, device=device)).view(1, 1, T, T)
        for block in self.blocks:
            x = block(x, mask)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return logits, loss


# ============================================================
# 训练核心
# ============================================================
def _read_pairs(path, log):
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    if len(lines) % 2 != 0:
        log("[warning] 行数为奇数，最后一行忽略")
        lines = lines[:-1]
    pairs = []
    dropped = 0
    for i in range(0, len(lines), 2):
        u, a = normalize(lines[i]), normalize(lines[i + 1])
        if not u or not a:
            continue
        if len(a.split()) > 60:
            dropped += 1
            continue
        pairs.append((u, a))
    log(f"[data] 有效对话: {len(pairs)} 轮 (过滤过长: {dropped})")
    return pairs


def build_tokenizer(pairs, min_freq, vocab_size, max_seq_len, log):
    vocab = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
    counter = Counter()
    for u, a in pairs:
        counter.update(u.split())
        counter.update(a.split())
    frequent = [(w, c) for w, c in counter.most_common() if c >= min_freq]
    limit = max(0, vocab_size - len(vocab))
    for w, _ in frequent[:limit]:
        if w not in vocab:
            vocab[w] = len(vocab)
    log(f"[tokenizer] 原始唯一词: {len(counter)}, min_freq={min_freq} 过滤后: {len(frequent)}, "
        f"实际词表: {len(vocab)}")
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=max_seq_len)
    return tokenizer


def build_sequences(pairs, tokenizer, max_len, log):
    user_tag = tokenizer.token_to_id("<|user|>")
    asst_tag = tokenizer.token_to_id("<|assistant|>")
    eos = tokenizer.token_to_id("</s>")
    samples = []
    for u, a in pairs:
        u_ids = tokenizer.encode(u).ids
        a_ids = tokenizer.encode(a).ids
        seq = [user_tag] + u_ids + [asst_tag] + a_ids + [eos]
        mask = [0] * (len(u_ids) + 2) + [1] * (len(a_ids) + 1)
        if len(seq) > max_len:
            seq, mask = seq[:max_len], mask[:max_len]
        if len(seq) < 5:
            continue
        samples.append((seq, mask))
    avg = sum(len(s) for s, _ in samples) / max(1, len(samples))
    log(f"[data] 训练序列: {len(samples)} 条，平均长度 {avg:.1f}")
    return samples


class ChatDataset(torch.utils.data.Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        seq, mask = self.samples[i]
        return torch.tensor(seq, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def collate_fn(batch, pad_id):
    seqs, masks = zip(*batch)
    max_len = max(len(s) for s in seqs)
    out_s, out_m = [], []
    for s, m in zip(seqs, masks):
        pad = max_len - len(s)
        out_s.append(torch.cat([s, torch.full((pad,), pad_id, dtype=torch.long)]))
        out_m.append(torch.cat([m, torch.zeros(pad, dtype=torch.long)]))
    return torch.stack(out_s), torch.stack(out_m)


def compute_params(n_seq, vocab_size, cfg, log):
    max_len = cfg["max_seq_len"]
    d_model = cfg["d_model"]

    if max_len <= 128:
        micro_bs = 32
    elif max_len <= 256:
        micro_bs = 16
    elif max_len <= 512:
        micro_bs = 8
    else:
        micro_bs = 4
    if d_model >= 512:
        micro_bs = max(2, micro_bs // 2)
    if vocab_size <= 8000:
        micro_bs = min(64, micro_bs * 2)

    effective_bs = 32 if n_seq >= 5000 else 16
    micro_bs = min(micro_bs, effective_bs)
    grad_accum = max(1, effective_bs // micro_bs)
    effective_bs = micro_bs * grad_accum
    steps_per_epoch = max(1, math.ceil(n_seq / effective_bs))

    if n_seq < 200:
        target_steps = 2000
    elif n_seq < 1000:
        target_steps = 4000
    elif n_seq < 5000:
        target_steps = 6000
    elif n_seq < 50000:
        target_steps = 9000
    else:
        target_steps = 12000

    auto_epochs = max(4, min(round(target_steps / steps_per_epoch), 100))
    if cfg.get("max_epochs", 0) > 0:
        epochs = min(auto_epochs, cfg["max_epochs"])
    else:
        epochs = auto_epochs

    lr = 3e-4 * math.sqrt(effective_bs / 16.0)
    if n_seq < 200:
        lr *= 0.6
    elif n_seq < 1000:
        lr *= 0.8
    elif n_seq < 50000:
        lr *= 0.4
    else:
        lr *= 0.35
    lr = min(lr, 5e-4) * cfg.get("lr_scale", 1.0)

    if n_seq < 200:
        dropout, weight_decay = 0.30, 0.10
    elif n_seq < 1000:
        dropout, weight_decay = 0.25, 0.08
    elif n_seq < 5000:
        dropout, weight_decay = 0.20, 0.05
    else:
        dropout, weight_decay = 0.15, 0.02

    total_steps = epochs * steps_per_epoch
    warmup = max(200, int(total_steps * 0.05))

    params = {
        "micro_batch_size": micro_bs,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": effective_bs,
        "steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "warmup_steps": warmup,
        "total_opt_steps": total_steps,
    }
    log("[adaptive] " + ", ".join(f"{k}={v}" for k, v in params.items()))
    return params


def setup_amp(device):
    if device.type != "cuda":
        return None, lambda: contextlib.nullcontext()
    try:
        scaler = torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler()

    def ctx():
        try:
            return torch.amp.autocast("cuda", dtype=torch.float16)
        except AttributeError:
            return torch.cuda.amp.autocast(dtype=torch.float16)
    return scaler, ctx


def make_lr_lambda(warmup, total):
    def fn(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total - warmup)
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn


@torch.no_grad()
def evaluate(model, loader, device, autocast_ctx):
    model.eval()
    total_loss, total_tok = 0.0, 0
    for seqs, masks in loader:
        seqs = seqs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        inputs = seqs[:, :-1]
        targets = seqs[:, 1:].masked_fill(masks[:, 1:] == 0, -100)
        with autocast_ctx():
            logits, _ = model(inputs)
        logits = logits.float()
        for i in range(seqs.size(0)):
            tg = targets[i]
            valid = tg != -100
            n = int(valid.sum().item())
            if n == 0:
                continue
            loss_sum = F.cross_entropy(
                logits[i][valid], tg[valid], reduction="sum"
            ).item()
            total_loss += loss_sum
            total_tok += n
    return (total_loss / total_tok) if total_tok > 0 else float("nan"), total_tok


def train_model(cfg, log, stop_event):
    random.seed(cfg.get("seed", 42))
    torch.manual_seed(cfg.get("seed", 42))

    device = torch.device("cuda" if cfg["use_gpu"] and torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    log(f"[setup] device={device}, AMP={'on' if use_amp else 'off'}")
    if use_amp:
        torch.cuda.reset_peak_memory_stats()

    pairs = _read_pairs(cfg["data_path"], log)
    if len(pairs) < 50:
        raise ValueError("数据太少（<50 轮），请换更大的数据文件")

    tokenizer = build_tokenizer(
        pairs, cfg["min_word_freq"], cfg["vocab_size"],
        cfg["max_seq_len"], log
    )
    pad_id = tokenizer.token_to_id("<pad>")
    vocab_size = tokenizer.get_vocab_size()

    samples = build_sequences(pairs, tokenizer, cfg["max_seq_len"], log)
    if len(samples) < 10:
        raise ValueError("训练序列太少")

    p = compute_params(len(samples), vocab_size, cfg, log)
    total_epochs = p["epochs"]
    patience = min(10, max(2, total_epochs // 4))
    min_epochs = min(30, max(2, total_epochs // 3))
    log(f"[early-stop] total_epochs={total_epochs}, patience={patience}, min_epochs={min_epochs}")

    random.shuffle(samples)
    n_val = 0
    if len(samples) >= 500:
        n_val = max(500, int(len(samples) * 0.05))
        n_val = min(n_val, 3000, len(samples) - 1)
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]
    log(f"[data] train={len(train_samples)}, val={len(val_samples)}")

    collate = partial(collate_fn, pad_id=pad_id)
    train_loader = torch.utils.data.DataLoader(
        ChatDataset(train_samples),
        batch_size=p["micro_batch_size"],
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = None
    if n_val:
        val_loader = torch.utils.data.DataLoader(
            ChatDataset(val_samples),
            batch_size=p["micro_batch_size"],
            shuffle=False,
            collate_fn=collate,
        )

    model = MiniGPT(
        vocab_size=vocab_size,
        max_len=cfg["max_seq_len"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        dropout=p["dropout"],
    ).to(device)
    log(f"[model] 参数量: {sum(x.numel() for x in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(p["warmup_steps"], p["total_opt_steps"])
    )
    scaler, autocast_ctx = setup_amp(device)

    grad_accum = p["grad_accum_steps"]
    global_step = 0
    best_metric = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    metric_name = "train_loss"
    stopped = False

    def optimizer_step():
        nonlocal global_step
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        global_step += 1

    for epoch in range(1, p["epochs"] + 1):
        if stop_event.is_set():
            log("[stop] 用户请求停止，提前退出")
            stopped = True
            break

        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss, epoch_batches = 0.0, 0
        t0 = time.time()

        for micro_step, (seqs, masks) in enumerate(train_loader):
            if stop_event.is_set():
                log("[stop] 用户请求停止，提前退出")
                stopped = True
                break

            seqs = seqs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            inputs = seqs[:, :-1]
            targets = seqs[:, 1:].masked_fill(masks[:, 1:] == 0, -100)

            with autocast_ctx():
                logits, _ = model(inputs)
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)),
                targets.view(-1), ignore_index=-100,
            )
            loss_scaled = loss / grad_accum
            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            epoch_loss += loss.item()
            epoch_batches += 1

            if (micro_step + 1) % grad_accum == 0:
                optimizer_step()
                if global_step % 100 == 0:
                    mem = torch.cuda.max_memory_allocated() / 1e9 if use_amp else 0.0
                    log(f"  step {global_step:5d} | loss {loss.item():.4f} "
                        f"| lr {scheduler.get_last_lr()[0]:.2e} | 峰值显存 {mem:.2f}GB")

        if stopped:
            break

        if len(train_loader) % grad_accum != 0:
            optimizer_step()

        avg_train = epoch_loss / max(1, epoch_batches)
        dt = time.time() - t0

        if val_loader is not None:
            val_loss, val_tok = evaluate(model, val_loader, device, autocast_ctx)
            metric = val_loss
            metric_name = "val_loss"
            msg = (f"Epoch {epoch:03d}/{p['epochs']} | train {avg_train:.4f} "
                   f"| val {val_loss:.4f} ({val_tok}t) | {dt:.1f}s")
        else:
            metric, metric_name = avg_train, "train_loss"
            msg = f"Epoch {epoch:03d}/{p['epochs']} | train {avg_train:.4f} | {dt:.1f}s"

        improved = (not math.isnan(metric)) and (metric < best_metric - 1e-4)
        if improved:
            best_metric = metric
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({
                "model_state": model.state_dict(),
                "config": cfg,
                "vocab": tokenizer.get_vocab(),
                "vocab_size": vocab_size,
                "adaptive_params": p,
                "best_epoch": best_epoch,
                "best_metric": best_metric,
                "metric_name": metric_name,
            }, cfg["checkpoint_path"])
            msg += f" | *saved ({metric_name}={best_metric:.4f})"
        else:
            no_improve += 1
            msg += f" | no improve {no_improve}/{patience}"

        log(msg)

        if no_improve >= patience and epoch >= min_epochs:
            log(f"[early stop] {metric_name} 连续 {patience} 个 epoch 未改善，停止训练。")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        log(f"[done] 已恢复最佳权重: epoch={best_epoch}, {metric_name}={best_metric:.4f}")
    else:
        log("[warning] 没有保存任何最佳权重（可能一开始就被中断）")

    if use_amp:
        log(f"[done] 峰值显存: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    log(f"[done] 模型已保存到 {cfg['checkpoint_path']}")


# ============================================================
# 聊天引擎
# ============================================================
class ChatEngine:
    def __init__(self, ckpt_path, device_str):
        self.device = torch.device(device_str)
        try:
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location=self.device)

        self.cfg = ckpt.get("config", {})
        vocab = ckpt.get("vocab")
        if vocab is None:
            raise ValueError(f"{ckpt_path} 里没有保存 vocab，请用新版训练脚本重新训练。")

        self.tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        self.tokenizer.enable_truncation(max_length=self.cfg["max_seq_len"])

        vocab_size = ckpt.get("vocab_size", len(vocab))
        self.model = MiniGPT(
            vocab_size=vocab_size,
            max_len=self.cfg["max_seq_len"],
            d_model=self.cfg["d_model"],
            n_heads=self.cfg["n_heads"],
            n_layers=self.cfg["n_layers"],
            d_ff=self.cfg["d_ff"],
            dropout=self.cfg.get("dropout", 0.15),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.best_epoch = ckpt.get("best_epoch", "?")
        self.best_metric = ckpt.get("best_metric", float("nan"))
        self.metric_name = ckpt.get("metric_name", "?")
        self.max_len = self.cfg["max_seq_len"]

    @torch.no_grad()
    def reply(self, user_input, temperature=0.4, top_k=10,
              repetition_penalty=1.3, max_new_tokens=60):
        model = self.model
        tokenizer = self.tokenizer
        device = self.device

        user_input = normalize(user_input)
        user_tag = tokenizer.token_to_id("<|user|>")
        asst_tag = tokenizer.token_to_id("<|assistant|>")
        eos = tokenizer.token_to_id("</s>")

        ids = [user_tag] + tokenizer.encode(user_input).ids + [asst_tag]
        ids = torch.tensor([ids], dtype=torch.long, device=device)

        amp_ctx = (torch.amp.autocast("cuda", dtype=torch.float16)
                   if device.type == "cuda" else contextlib.nullcontext())

        generated = []
        for _ in range(max_new_tokens):
            idx_cond = ids[:, -self.max_len:]
            with amp_ctx:
                logits, _ = model(idx_cond)
            logits = logits[:, -1, :].float()

            if repetition_penalty != 1.0 and generated:
                for tok in set(generated[-12:]):
                    if logits[0, tok] > 0:
                        logits[0, tok] /= repetition_penalty
                    else:
                        logits[0, tok] *= repetition_penalty

            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
            generated.append(next_id.item())
            if next_id.item() == eos:
                break

        full = ids[0].tolist()
        try:
            start = full.index(asst_tag) + 1
        except ValueError:
            start = 0
        special = {tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
        out_ids = [i for i in full[start:] if i not in special]
        id_to_token = {v: k for k, v in tokenizer.get_vocab().items()}
        text = " ".join(id_to_token.get(i, "<unk>") for i in out_ids)
        return postprocess(text)


# ============================================================
# 数据集下载与转换
# ============================================================
def diagnose_network():
    lines = []
    lines.append(f"[diag] HF_ENDPOINT = {os.environ.get('HF_ENDPOINT', '(not set)')}")
    lines.append(f"[diag] HTTP_PROXY  = {os.environ.get('HTTP_PROXY') or os.environ.get('http_proxy') or '(not set)'}")
    lines.append(f"[diag] HTTPS_PROXY = {os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or '(not set)'}")

    for host in ["hf-mirror.com", "huggingface.co"]:
        lines.append(f"[diag] DNS: {host} ...")
        try:
            ip = socket.gethostbyname(host)
            lines.append(f"[diag]   -> {host} resolved to {ip}")
        except Exception as e:
            lines.append(f"[diag]   -> DNS failed: {type(e).__name__}: {e}")
            continue

        lines.append(f"[diag] HTTPS: {host}:443 ...")
        try:
            sock = socket.create_connection((host, 443), timeout=8)
            sock.close()
            lines.append(f"[diag]   -> {host}:443 connected")
        except Exception as e:
            lines.append(f"[diag]   -> {host}:443 failed: {type(e).__name__}: {e}")

    if HF_HUB_OK:
        lines.append("[diag] HfApi.list_datasets ...")
        try:
            api = HfApi()
            results = list(api.list_datasets(search="test", limit=1))
            lines.append(f"[diag]   -> HfApi OK, returned {len(results)}")
        except Exception as e:
            lines.append(f"[diag]   -> HfApi failed: {type(e).__name__}: {e}")

    return lines


def search_hf_datasets(query, limit=30):
    if not HF_HUB_OK:
        return [], "huggingface_hub not installed. Run: pip install huggingface_hub"

    try:
        api = HfApi()
    except Exception as e:
        return [], f"Failed to create HfApi: {type(e).__name__}: {e}"

    attempts = [
        dict(search=query, limit=limit, sort="downloads", direction=-1),
        dict(search=query, limit=limit, sort="downloads"),
        dict(search=query, limit=limit),
    ]

    last_sig_err = None
    results = None
    for kwargs in attempts:
        try:
            results = list(api.list_datasets(**kwargs))
            break
        except TypeError as e:
            last_sig_err = e
            continue
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            lower = msg.lower()
            if "timeout" in lower or "timed out" in lower:
                msg += "\n  -> Timeout. Enable a VPN/proxy, or set HF_ENDPOINT=https://hf-mirror.com"
            elif "connection" in lower or "connectionerror" in lower:
                msg += "\n  -> Connection failed. Check network, firewall, or proxy settings."
            elif "ssl" in lower or "certificate" in lower:
                msg += "\n  -> SSL certificate error. Check system time or proxy HTTPS interception."
            elif "401" in lower or "403" in lower or "unauthorized" in lower:
                msg += "\n  -> Authorization required. Set HF_TOKEN or choose a public dataset."
            return [], msg

    if results is None:
        return [], (
            f"HfApi.list_datasets failed (tried multiple argument combinations).\n"
            f"Last signature error: {type(last_sig_err).__name__}: {last_sig_err}\n"
            f"Try: pip install -U huggingface_hub"
        )

    if not results:
        return [], f"0 results (query: {query}). Try a broader keyword like conversation / chat / dialogue."

    return [
        {
            "id": r.id,
            "downloads": getattr(r, "downloads", 0) or 0,
            "likes": getattr(r, "likes", 0) or 0,
        }
        for r in results
    ], None


def _try_extract_pairs_from_dict(ex):
    u = a = None

    u_keys = ["input", "instruction", "question", "prompt", "user", "human"]
    a_keys = ["output", "response", "answer", "assistant", "gpt", "bot"]

    for k in u_keys:
        v = ex.get(k)
        if isinstance(v, str) and v.strip():
            u = v.strip()
            break
    for k in a_keys:
        v = ex.get(k)
        if isinstance(v, str) and v.strip():
            a = v.strip()
            break

    if u and a:
        return [(u, a)]

    for key in ["dialog", "messages", "conversations", "conversation"]:
        val = ex.get(key)
        if not isinstance(val, (list, tuple)):
            continue
        turns = []
        for item in val:
            if isinstance(item, str):
                turns.append(item)
            elif isinstance(item, dict):
                role = str(item.get("role", item.get("from", ""))).lower()
                content = item.get("content", item.get("value", ""))
                if isinstance(content, str) and content.strip():
                    if "user" in role or "human" in role:
                        turns.append(("u", content.strip()))
                    elif "assistant" in role or "gpt" in role or "bot" in role:
                        turns.append(("a", content.strip()))
        pairs = []
        i = 0
        while i < len(turns) - 1:
            if isinstance(turns[i], tuple) and isinstance(turns[i + 1], tuple):
                if turns[i][0] == "u" and turns[i + 1][0] == "a":
                    pairs.append((turns[i][1], turns[i + 1][1]))
                    i += 2
                    continue
            i += 1
        if pairs:
            return pairs

    for key in ["dialog", "utterances"]:
        val = ex.get(key)
        if isinstance(val, list) and all(isinstance(x, str) for x in val):
            pairs = []
            for i in range(0, len(val) - 1, 2):
                pairs.append((val[i], val[i + 1]))
            return pairs

    return []


PREFERRED_TRAIN_SPLITS = ("train", "train_sft", "train_0", "train1", "training")
FALLBACK_SPLITS = ("train", "train_sft", "validation", "valid", "dev", "test_sft", "test")


def _pick_split_candidates(available):
    """按优先级给出要尝试的 split 名。

    很多数据集没有 train/validation，而是 train_sft/test_sft 这种命名；
    所以先看数据集实际有哪些 split，再决定试哪些，避免硬编码报
    ValueError: Unknown split "train"。
    """
    names = [str(s) for s in (available or [])]
    ordered = []

    def push(name):
        if name and name not in ordered:
            ordered.append(name)

    for name in PREFERRED_TRAIN_SPLITS:
        if not names or name in names:
            push(name)

    for name in names:
        if "train" in name.lower():
            push(name)

    for name in names:
        push(name)

    if not ordered:
        for name in FALLBACK_SPLITS:
            push(name)

    return ordered


def _dataset_config_splits(dataset_id, log):
    """查数据集实际存在的 (配置, split) 组合，查不到就返回空列表。"""
    if not DATASETS_META_OK:
        return []

    configs = [None]
    try:
        found = list(get_dataset_config_names(dataset_id))
        if found:
            configs = [None] + found[:5]
            log("[download] 配置：" + ", ".join(found[:5]))
    except Exception as e:
        log("[download] 无法枚举配置：%s: %s" % (type(e).__name__, e))

    plans = []
    for cfg in configs:
        try:
            splits = list(get_dataset_split_names(dataset_id, cfg))
        except Exception:
            continue
        if splits:
            log("[download] 配置 %s 的 split：%s" % (cfg or "(默认)", ", ".join(splits)))
            plans.append((cfg, splits))
    return plans


def download_and_convert_dataset(dataset_id, output_path, log):
    if not DATASETS_OK:
        raise RuntimeError("datasets is not installed. Run: pip install datasets")

    log(f"[download] Loading {dataset_id} ...")

    plans = [(cfg, _pick_split_candidates(splits))
             for cfg, splits in _dataset_config_splits(dataset_id, log)]
    # 兜底：元数据接口不可用时，直接按常见 split 名试
    plans.append((None, list(FALLBACK_SPLITS)))

    ds = None
    last_err = None
    tried = []
    for cfg, candidates in plans:
        for split in candidates:
            label = f"{cfg}/{split}" if cfg else split
            if label in tried:
                continue
            tried.append(label)
            try:
                kwargs = {"split": split}
                if cfg:
                    kwargs["name"] = cfg
                ds = load_dataset(dataset_id, **kwargs)
                log(f"[download] {label}: {len(ds)} rows")
                break
            except Exception as e:
                last_err = e
                log(f"[download] {label} failed: {type(e).__name__}: {e}")
        if ds is not None:
            break

    if ds is None:
        raise RuntimeError(
            f"Failed to load {dataset_id}.\n"
            f"Possible causes: network restrictions, gated dataset, or no usable split.\n"
            f"Tried: {', '.join(tried)}\n"
            f"Original error: {type(last_err).__name__}: {last_err}"
        )

    pairs = []
    dropped = 0
    for ex in ds:
        found = _try_extract_pairs_from_dict(ex)
        if not found:
            dropped += 1
            continue
        for u, a in found:
            u_norm = normalize(u)
            a_norm = normalize(a)
            if not u_norm or not a_norm:
                continue
            if len(a_norm.split()) > 80:
                continue
            pairs.append((u_norm, a_norm))

    log(f"[convert] Extracted {len(pairs)} pairs, dropped {dropped} unrecognized rows")
    if not pairs:
        raise RuntimeError(
            "No pairs extracted from this dataset. Its field format may not be auto-detectable. "
            "Try a different keyword, or prepare data manually."
        )

    random.shuffle(pairs)
    with open(output_path, "w", encoding="utf-8") as f:
        for u, a in pairs:
            f.write(u + "\n")
            f.write(a + "\n")

    log(f"[done] Saved {len(pairs)} pairs to {output_path}")
    return output_path


# ============================================================
# GUI
# ============================================================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ZyncArchitect GPT 训练器 / Trainer")
        self.geometry("980x780")
        self.minsize(860, 660)

        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Microsoft YaHei", 18, "bold"))
        style.configure("Big.TButton", font=("Microsoft YaHei", 13), padding=10)
        style.configure("TLabel", font=("Microsoft YaHei", 10))
        style.configure("TButton", font=("Microsoft YaHei", 10))
        style.configure("TLabelframe.Label", font=("Microsoft YaHei", 10, "bold"))

        self.container = tk.Frame(self)
        self.container.pack(fill="both", expand=True)

        self.lang = "zh"
        self.page_name = "main"
        self.page_generation = 0
        self.current_page = None
        self.show_main()

    # ---------- 翻译 / 语言切换 ----------
    def t(self, key, **kw):
        text = TEXTS.get(self.lang, TEXTS["zh"]).get(key, key)
        if kw:
            try:
                text = text.format(**kw)
            except Exception:
                pass
        return text

    def _switch_lang(self):
        if self.page_name in ("main", "tutorial"):
            self.lang = "en" if self.lang == "zh" else "zh"
            self._rebuild_current_page()
            return

        target = "English" if self.lang == "zh" else "中文"
        if messagebox.askyesno(
            self.t("switch_lang_title"),
            self.t("switch_lang_msg", target=target),
        ):
            self.lang = "en" if self.lang == "zh" else "zh"
            self._rebuild_current_page()

    def _rebuild_current_page(self):
        dispatch = {
            "main": self.show_main,
            "train": self.show_train,
            "chat": self.show_chat,
            "download": self.show_download,
            "tutorial": self.show_tutorial,
        }
        dispatch.get(self.page_name, self.show_main)()

    # ---------- 通用 ----------
    def clear(self):
        if self.current_page is not None:
            try:
                self.current_page.destroy()
            except Exception:
                pass
            self.current_page = None

    def _top_bar(self, page, show_diag=False):
        top = tk.Frame(page)
        top.pack(fill="x", padx=10, pady=5)
        ttk.Button(top, text=self.t("btn_back"), command=self.show_main).pack(side="left")
        ttk.Button(top, text=self.t("btn_lang"), command=self._switch_lang).pack(side="right", padx=(5, 0))
        if show_diag:
            self._diag_btn = ttk.Button(top, text=self.t("btn_diag"), command=self._run_diagnose)
            self._diag_btn.pack(side="right", padx=5)
        return top

    # ---------- 主菜单 ----------
    def show_main(self):
        self.page_name = "main"
        self.page_generation += 1
        self.clear()

        page = tk.Frame(self.container)
        page.pack(fill="both", expand=True)
        self.current_page = page

        top_right = tk.Frame(page)
        top_right.place(relx=1.0, y=10, x=-10, anchor="ne")
        ttk.Button(top_right, text=self.t("btn_lang"), command=self._switch_lang).pack()

        tk.Label(page, text=self.t("app_title"),
                 font=("Microsoft YaHei", 22, "bold"), pady=20).pack()

        info = tk.Frame(page)
        info.pack(pady=5)
        if TORCH_OK:
            gpu = self.t("gpu_available") if torch.cuda.is_available() else self.t("gpu_unavailable")
            device = "CUDA" if torch.cuda.is_available() else "CPU"
            tk.Label(info, text=self.t("status_pytorch", gpu=gpu, device=device),
                     font=("Microsoft YaHei", 10), fg="#555").pack()
        else:
            tk.Label(info, text=self.t("status_pytorch_error", err=IMPORT_ERROR),
                     font=("Microsoft YaHei", 10), fg="red").pack()

        btn_frame = tk.Frame(page)
        btn_frame.pack(pady=30)

        ttk.Button(btn_frame, text=self.t("btn_train"), style="Big.TButton",
                   width=24, command=self.show_train).pack(pady=8)
        ttk.Button(btn_frame, text=self.t("btn_chat"), style="Big.TButton",
                   width=24, command=self.show_chat).pack(pady=8)
        ttk.Button(btn_frame, text=self.t("btn_download"), style="Big.TButton",
                   width=24, command=self.show_download).pack(pady=8)
        ttk.Button(btn_frame, text=self.t("btn_tutorial"), style="Big.TButton",
                   width=24, command=self.show_tutorial).pack(pady=8)

        tk.Label(page, text=self.t("main_hint"),
                 font=("Microsoft YaHei", 9), fg="#888").pack(side="bottom", pady=15)

    # ---------- 下载页 ----------
    def show_download(self):
        self.page_name = "download"
        self.page_generation += 1
        gen = self.page_generation
        self.clear()

        page = tk.Frame(self.container)
        page.pack(fill="both", expand=True)
        self.current_page = page

        self._top_bar(page, show_diag=True)

        tk.Label(page, text=self.t("download_title"),
                 font=("Microsoft YaHei", 16, "bold")).pack(pady=5)

        if not HF_HUB_OK:
            tk.Label(page, text=self.t("hf_not_installed"),
                     fg="red", font=("Microsoft YaHei", 10)).pack(pady=20)
            return

        tk.Label(page, text=self.t("download_warning"),
                 fg="#c62828", font=("Microsoft YaHei", 9)).pack(pady=2)

        search_frame = tk.Frame(page)
        search_frame.pack(fill="x", padx=10, pady=5)
        tk.Label(search_frame, text=self.t("lbl_search_keyword"),
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.search_var = tk.StringVar(value="conversation")
        entry = tk.Entry(search_frame, textvariable=self.search_var,
                         font=("Microsoft YaHei", 10))
        entry.pack(side="left", fill="x", expand=True, padx=5)
        entry.bind("<Return>", lambda e: self._do_search())
        self.search_btn = ttk.Button(search_frame, text=self.t("btn_search"),
                                     command=self._do_search)
        self.search_btn.pack(side="left")

        list_frame = ttk.LabelFrame(page, text=self.t("frame_results"))
        list_frame.pack(fill="both", expand=True, padx=10, pady=5)

        columns = ("id", "downloads", "likes")
        self.result_tree = ttk.Treeview(list_frame, columns=columns, show="headings", height=10)
        self.result_tree.heading("id", text=self.t("col_dataset_id"))
        self.result_tree.heading("downloads", text=self.t("col_downloads"))
        self.result_tree.heading("likes", text=self.t("col_likes"))
        self.result_tree.column("id", width=400)
        self.result_tree.column("downloads", width=100, anchor="e")
        self.result_tree.column("likes", width=80, anchor="e")
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.result_tree.yview)
        self.result_tree.configure(yscrollcommand=scrollbar.set)
        self.result_tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        action_frame = tk.Frame(page)
        action_frame.pack(fill="x", padx=10, pady=8)
        tk.Label(action_frame, text=self.t("lbl_save_as"),
                 font=("Microsoft YaHei", 10)).pack(side="left")
        self.download_path_var = tk.StringVar(value="training_data.txt")
        tk.Entry(action_frame, textvariable=self.download_path_var, width=30).pack(side="left", padx=5)
        ttk.Button(action_frame, text=self.t("btn_browse"),
                   command=self._pick_download_path).pack(side="left")
        self.download_btn = ttk.Button(action_frame, text=self.t("btn_download_convert"),
                                       command=self._do_download)
        self.download_btn.pack(side="left", padx=15)

        self.download_log = scrolledtext.ScrolledText(page, height=12, font=("Consolas", 9))
        self.download_log.pack(fill="both", expand=True, padx=10, pady=5)

        self.download_queue = queue.Queue()
        self._poll_download_log(gen)

    def _poll_download_log(self, gen):
        if gen != self.page_generation:
            return
        try:
            if self.download_log is None:
                return
            while True:
                msg = self.download_queue.get_nowait()
                self.download_log.insert(tk.END, msg + "\n")
                self.download_log.see(tk.END)
        except queue.Empty:
            pass
        except Exception:
            return
        try:
            if self.download_log.winfo_exists():
                self.after(80, lambda: self._poll_download_log(gen))
        except Exception:
            pass

    def _run_diagnose(self):
        if getattr(self, "download_log", None) is None:
            return
        self.download_log.insert(tk.END, self.t("diag_header") + "\n")
        self.download_log.see(tk.END)

        def run():
            try:
                lines = diagnose_network()
            except Exception as e:
                lines = [f"[diag] Exception: {type(e).__name__}: {e}"]
            for line in lines:
                self.download_queue.put(line)

        threading.Thread(target=run, daemon=True).start()

    def _do_search(self):
        query = self.search_var.get().strip()
        if not query:
            return
        self.result_tree.delete(*self.result_tree.get_children())
        self.download_log.insert(tk.END, self.t("search_start", q=query) + "\n")
        self.download_log.insert(tk.END, self.t("search_requesting") + "\n")
        self.download_log.see(tk.END)
        self.search_btn.configure(state="disabled")

        def run():
            results, err = search_hf_datasets(query, limit=30)
            self.after(0, lambda: self._show_search_results(results, err))

        threading.Thread(target=run, daemon=True).start()

    def _show_search_results(self, results, err):
        self.search_btn.configure(state="normal")
        self.result_tree.delete(*self.result_tree.get_children())

        if err is not None:
            self.download_log.insert(tk.END, self.t("search_failed_header") + "\n")
            self.download_log.insert(tk.END, self.t("search_error", err=err) + "\n")
            self.download_log.insert(tk.END, self.t("search_suggest") + "\n")
            self.download_log.see(tk.END)
            return

        if not results:
            self.download_log.insert(tk.END, self.t("search_no_result") + "\n")
            self.download_log.see(tk.END)
            return

        for r in results:
            self.result_tree.insert("", "end", values=(r["id"], r["downloads"], r["likes"]))
        self.download_log.insert(tk.END, self.t("search_found", n=len(results)) + "\n")
        self.download_log.see(tk.END)

    def _pick_download_path(self):
        path = filedialog.asksaveasfilename(
            title="Save training data",
            defaultextension=".txt",
            initialfile="training_data.txt",
            filetypes=[("Text files", "*.txt")],
        )
        if path:
            self.download_path_var.set(path)

    def _do_download(self):
        selection = self.result_tree.selection()
        if not selection:
            messagebox.showwarning(self.t("warning_title"), self.t("msg_select_dataset"))
            return

        item = self.result_tree.item(selection[0])
        dataset_id = item["values"][0]
        output_path = self.download_path_var.get().strip()
        if not output_path:
            messagebox.showerror(self.t("err_title"), self.t("msg_need_save_path"))
            return

        self.download_btn.configure(state="disabled")
        self.download_log.insert(tk.END, self.t("download_start", id=dataset_id) + "\n")
        self.download_log.see(tk.END)

        def log(msg):
            self.download_queue.put(msg)

        def run():
            try:
                download_and_convert_dataset(dataset_id, output_path, log)
            except Exception as e:
                self.download_queue.put(f"[error] {type(e).__name__}: {e}")
                self.download_queue.put(self.t("download_failed_hint"))
            finally:
                self.after(0, lambda: self.download_btn.configure(state="normal"))

        threading.Thread(target=run, daemon=True).start()

    # ---------- 训练页 ----------
    def show_train(self):
        if not TORCH_OK:
            messagebox.showerror(self.t("err_title"),
                                 self.t("msg_pytorch_not_ready", err=IMPORT_ERROR))
            return

        self.page_name = "train"
        self.page_generation += 1
        gen = self.page_generation
        self.clear()

        page = tk.Frame(self.container)
        page.pack(fill="both", expand=True)
        self.current_page = page

        self._top_bar(page)

        tk.Label(page, text=self.t("train_title"),
                 font=("Microsoft YaHei", 16, "bold")).pack(pady=5)

        file_frame = ttk.LabelFrame(page, text=self.t("frame_data_save"))
        file_frame.pack(fill="x", padx=10, pady=5)

        self.train_data_var = tk.StringVar(value=self._default_data_path())
        self.ckpt_var = tk.StringVar(value="model.pt")

        row1 = tk.Frame(file_frame)
        row1.pack(fill="x", padx=5, pady=5)
        tk.Label(row1, text=self.t("lbl_train_data"), width=10, anchor="w").pack(side="left")
        tk.Entry(row1, textvariable=self.train_data_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(row1, text=self.t("btn_browse"),
                   command=self._pick_train_data).pack(side="left")

        row2 = tk.Frame(file_frame)
        row2.pack(fill="x", padx=5, pady=5)
        tk.Label(row2, text=self.t("lbl_save_model"), width=10, anchor="w").pack(side="left")
        tk.Entry(row2, textvariable=self.ckpt_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(row2, text=self.t("btn_browse"),
                   command=self._pick_ckpt).pack(side="left")

        gpu_frame = tk.Frame(file_frame)
        gpu_frame.pack(fill="x", padx=5, pady=5)
        self.use_gpu_var = tk.BooleanVar(value=torch.cuda.is_available())
        cb = tk.Checkbutton(gpu_frame, text=self.t("chk_use_gpu"),
                            variable=self.use_gpu_var,
                            font=("Microsoft YaHei", 10))
        cb.pack(side="left")
        if not torch.cuda.is_available():
            cb.configure(state="disabled")

        adv = ttk.LabelFrame(page, text=self.t("frame_advanced"))
        adv.pack(fill="x", padx=10, pady=5)

        self.param_vars = {}
        defaults = {
            "d_model": "384", "n_heads": "6", "n_layers": "6", "d_ff": "1536",
            "max_seq_len": "128", "min_word_freq": "3",
            "max_epochs": "0", "lr_scale": "1.0",
        }
        param_label_keys = {
            "d_model": "param_d_model", "n_heads": "param_n_heads", "n_layers": "param_n_layers",
            "d_ff": "param_d_ff", "max_seq_len": "param_max_seq_len",
            "min_word_freq": "param_min_word_freq", "max_epochs": "param_max_epochs",
            "lr_scale": "param_lr_scale",
        }

        for i, key in enumerate(defaults):
            r, c = divmod(i, 4)
            cell = tk.Frame(adv)
            cell.grid(row=r, column=c, padx=8, pady=4, sticky="w")
            tk.Label(cell, text=self.t(param_label_keys[key]) + ":", width=13, anchor="w").pack(side="left")
            v = tk.StringVar(value=defaults[key])
            self.param_vars[key] = v
            tk.Entry(cell, textvariable=v, width=8).pack(side="left")

        btn_row = tk.Frame(page)
        btn_row.pack(fill="x", padx=10, pady=8)
        self.train_btn = ttk.Button(btn_row, text=self.t("btn_start_train"),
                                    command=self._start_train)
        self.train_btn.pack(side="left")
        self.stop_btn = ttk.Button(btn_row, text=self.t("btn_stop"),
                                   command=self._stop_train, state="disabled")
        self.stop_btn.pack(side="left", padx=10)

        self.log_text = scrolledtext.ScrolledText(page, height=18, font=("Consolas", 9))
        self.log_text.pack(fill="both", expand=True, padx=10, pady=5)

        self.log_queue = queue.Queue()
        self.stop_event = threading.Event()
        self._poll_log(gen)

    def _default_data_path(self):
        for name in ["training_data.txt", "guppylm_formatted.txt", "chat_data.txt"]:
            if os.path.exists(name):
                return name
        return ""

    def _pick_train_data(self):
        path = filedialog.askopenfilename(
            title="Select training data",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self.train_data_var.set(path)

    def _pick_ckpt(self):
        path = filedialog.asksaveasfilename(
            title="Save model as",
            defaultextension=".pt",
            initialfile="model.pt",
            filetypes=[("PyTorch model", "*.pt")],
        )
        if path:
            self.ckpt_var.set(path)

    def _log(self, msg):
        self.log_queue.put(msg)

    def _poll_log(self, gen):
        if gen != self.page_generation:
            return
        try:
            if self.log_text is None:
                return
            while True:
                msg = self.log_queue.get_nowait()
                self.log_text.insert(tk.END, msg + "\n")
                self.log_text.see(tk.END)
        except queue.Empty:
            pass
        except Exception:
            return
        try:
            if self.log_text.winfo_exists():
                self.after(80, lambda: self._poll_log(gen))
        except Exception:
            pass

    def _start_train(self):
        data_path = self.train_data_var.get().strip()
        ckpt_path = self.ckpt_var.get().strip()

        if not data_path or not os.path.exists(data_path):
            messagebox.showerror(self.t("err_title"), self.t("msg_data_not_exist"))
            return
        if not ckpt_path:
            messagebox.showerror(self.t("err_title"), self.t("msg_need_ckpt_path"))
            return

        try:
            cfg = {
                "data_path": data_path,
                "checkpoint_path": ckpt_path,
                "use_gpu": self.use_gpu_var.get(),
                "d_model": int(self.param_vars["d_model"].get()),
                "n_heads": int(self.param_vars["n_heads"].get()),
                "n_layers": int(self.param_vars["n_layers"].get()),
                "d_ff": int(self.param_vars["d_ff"].get()),
                "max_seq_len": int(self.param_vars["max_seq_len"].get()),
                "min_word_freq": int(self.param_vars["min_word_freq"].get()),
                "max_epochs": int(self.param_vars["max_epochs"].get()),
                "lr_scale": float(self.param_vars["lr_scale"].get()),
                "vocab_size": 20000,
                "seed": 42,
            }
        except ValueError:
            messagebox.showerror(self.t("err_title"), self.t("msg_param_numeric"))
            return

        if cfg["d_model"] % cfg["n_heads"] != 0:
            messagebox.showerror(self.t("err_title"), self.t("msg_d_model_div"))
            return

        self.stop_event.clear()
        self.log_text.delete("1.0", tk.END)
        self.train_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

        def run():
            try:
                train_model(cfg, self._log, self.stop_event)
                self._log("\n=== 训练结束 / Training finished ===")
            except Exception as e:
                self._log(f"\n[error] {e}")
                self._log(traceback.format_exc())
            finally:
                self.after(0, self._on_train_done)

        threading.Thread(target=run, daemon=True).start()

    def _stop_train(self):
        self.stop_event.set()
        self._log("[stop] stopping after current step ...")

    def _on_train_done(self):
        try:
            self.train_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
        except Exception:
            pass

    # ---------- 聊天页 ----------
    def show_chat(self):
        if not TORCH_OK:
            messagebox.showerror(self.t("err_title"),
                                 self.t("msg_pytorch_not_ready", err=IMPORT_ERROR))
            return

        self.page_name = "chat"
        self.page_generation += 1
        self.clear()

        page = tk.Frame(self.container)
        page.pack(fill="both", expand=True)
        self.current_page = page

        self._top_bar(page)

        tk.Label(page, text=self.t("chat_title"),
                 font=("Microsoft YaHei", 16, "bold")).pack(pady=5)

        file_frame = ttk.LabelFrame(page, text=self.t("frame_model"))
        file_frame.pack(fill="x", padx=10, pady=5)

        row = tk.Frame(file_frame)
        row.pack(fill="x", padx=5, pady=5)
        tk.Label(row, text=self.t("lbl_model_file"), width=10, anchor="w").pack(side="left")
        self.chat_ckpt_var = tk.StringVar(value=self._default_ckpt_path())
        tk.Entry(row, textvariable=self.chat_ckpt_var).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(row, text=self.t("btn_browse"),
                   command=self._pick_chat_ckpt).pack(side="left")
        self.load_btn = ttk.Button(row, text=self.t("btn_load"), command=self._load_model)
        self.load_btn.pack(side="left", padx=5)

        self.load_status = tk.Label(file_frame, text=self.t("status_not_loaded"),
                                    fg="#888", font=("Microsoft YaHei", 9))
        self.load_status.pack(anchor="w", padx=10, pady=2)

        param_frame = ttk.LabelFrame(page, text=self.t("frame_gen_params"))
        param_frame.pack(fill="x", padx=10, pady=5)

        self.temp_var = tk.DoubleVar(value=0.4)
        self.topk_var = tk.IntVar(value=10)
        self.temp_label = tk.StringVar(value="0.40")
        self.topk_label = tk.StringVar(value="10")

        r1 = tk.Frame(param_frame)
        r1.pack(fill="x", padx=5, pady=3)
        tk.Label(r1, text=self.t("lbl_temp"), width=8, anchor="w").pack(side="left")
        ttk.Scale(r1, from_=0.1, to=1.5, variable=self.temp_var,
                  orient="horizontal", length=220,
                  command=lambda v: self.temp_label.set(f"{float(v):.2f}")).pack(side="left")
        tk.Label(r1, textvariable=self.temp_label, width=6, font=("Consolas", 10)).pack(side="left")

        r2 = tk.Frame(param_frame)
        r2.pack(fill="x", padx=5, pady=3)
        tk.Label(r2, text=self.t("lbl_topk"), width=8, anchor="w").pack(side="left")
        ttk.Scale(r2, from_=1, to=50, variable=self.topk_var,
                  orient="horizontal", length=220,
                  command=lambda v: self.topk_label.set(f"{int(float(v))}")).pack(side="left")
        tk.Label(r2, textvariable=self.topk_label, width=6, font=("Consolas", 10)).pack(side="left")

        self.chat_display = scrolledtext.ScrolledText(page, height=16, font=("Microsoft YaHei", 10),
                                                      state="disabled", wrap="word")
        self.chat_display.pack(fill="both", expand=True, padx=10, pady=5)
        self.chat_display.tag_configure("user", foreground="#1565c0", font=("Microsoft YaHei", 10, "bold"))
        self.chat_display.tag_configure("bot", foreground="#2e7d32", font=("Microsoft YaHei", 10, "bold"))
        self.chat_display.tag_configure("text", font=("Microsoft YaHei", 10))

        input_frame = tk.Frame(page)
        input_frame.pack(fill="x", padx=10, pady=8)
        self.chat_input = tk.Entry(input_frame, font=("Microsoft YaHei", 11))
        self.chat_input.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.chat_input.bind("<Return>", lambda e: self._send_chat())
        self.send_btn = ttk.Button(input_frame, text=self.t("btn_send"),
                                   command=self._send_chat, state="disabled")
        self.send_btn.pack(side="left")

        self.engine = None
        self.chat_busy = False

    def _default_ckpt_path(self):
        for name in ["model.pt", "guppy_model_best.pt", "chat_model_best.pt"]:
            if os.path.exists(name):
                return name
        return ""

    def _pick_chat_ckpt(self):
        path = filedialog.askopenfilename(
            title="Select model file",
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")],
        )
        if path:
            self.chat_ckpt_var.set(path)

    def _load_model(self):
        path = self.chat_ckpt_var.get().strip()
        if not path or not os.path.exists(path):
            messagebox.showerror(self.t("err_title"), self.t("msg_model_not_exist"))
            return
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.engine = ChatEngine(path, device)
            self.load_status.configure(
                text=self.t(
                    "status_loaded",
                    name=os.path.basename(path),
                    epoch=self.engine.best_epoch,
                    mname=self.engine.metric_name,
                    mval=f"{self.engine.best_metric:.4f}",
                    dev=device,
                ),
                fg="#2e7d32")
            self.send_btn.configure(state="normal")
        except Exception as e:
            messagebox.showerror(self.t("msg_load_failed"), str(e))

    def _append_chat(self, who, text):
        self.chat_display.configure(state="normal")
        tag_name = "user" if who == self.t("who_user") else "bot"
        self.chat_display.insert(tk.END, f"{who}: ", tag_name)
        self.chat_display.insert(tk.END, text + "\n\n", "text")
        self.chat_display.see(tk.END)
        self.chat_display.configure(state="disabled")

    def _send_chat(self):
        if self.engine is None or self.chat_busy:
            return
        text = self.chat_input.get().strip()
        if not text:
            return
        self.chat_input.delete(0, tk.END)
        self._append_chat(self.t("who_user"), text)
        self.chat_busy = True
        self.send_btn.configure(state="disabled")

        temp = float(self.temp_var.get())
        topk = int(self.topk_var.get())

        def run():
            try:
                reply = self.engine.reply(text, temperature=temp, top_k=topk)
            except Exception as e:
                reply = f"[error] {e}"
            self.after(0, lambda: self._on_reply(reply))

        threading.Thread(target=run, daemon=True).start()

    def _on_reply(self, reply):
        self._append_chat(self.t("who_bot"), reply)
        self.chat_busy = False
        self.send_btn.configure(state="normal")

    # ---------- 教程页 ----------
    def show_tutorial(self):
        self.page_name = "tutorial"
        self.page_generation += 1
        self.clear()

        page = tk.Frame(self.container)
        page.pack(fill="both", expand=True)
        self.current_page = page

        self._top_bar(page)

        tk.Label(page, text=self.t("tutorial_title"),
                 font=("Microsoft YaHei", 16, "bold")).pack(pady=5)

        text = scrolledtext.ScrolledText(page, wrap="word", font=("Microsoft YaHei", 10))
        text.pack(fill="both", expand=True, padx=10, pady=5)
        text.insert("1.0", self.t("tutorial_content"))
        text.configure(state="disabled")


if __name__ == "__main__":
    try:
        app = App()
        app.mainloop()
    except Exception:
        _log_crash(*sys.exc_info())
        raise
