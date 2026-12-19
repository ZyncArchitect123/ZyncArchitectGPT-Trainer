# ZyncArchitect GPT Trainer

[English](README.md) | [简体中文](README.zh-CN.md)

A desktop tool for training a small chat model from scratch. The GUI bundles dataset download, model training, and chat inference into one workflow.

## Installation

```bash
pip install torch tokenizers huggingface_hub datasets
```

For GPU users, install the CUDA build of PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
## GPU acceleration

GPU training is **only available when running from source**. The packaged
executable (`ZyncArchitect-Trainer-*.exe` / `.tar.gz`) ships with a CPU-only
build of PyTorch, so the "Use GPU" checkbox will be greyed out.

To train with an NVIDIA GPU:

1. Install Python 3.10–3.12
2. Install the CUDA build of PyTorch:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
3. Install the remaining dependencies:
   ```bash
   pip install tokenizers huggingface_hub datasets
   ```
4. Run from source:
   ```bash
   python main.py
   ```

The "Use GPU" checkbox will then be enabled and training will use CUDA
with FP16 mixed precision.
## Usage

### Launch

```bash
python main.py
```

### Step 1: Prepare data

Three options:

- Click **Download Training Data** on the main menu, enter a keyword (e.g. `conversation`, `chat`, `dialogue`), pick a dataset, and click **Download & Convert**. The program auto-detects common field formats and converts them into the training format.
- Prepare a `.txt` file yourself: two lines per pair — the first line is the user message, the second line is the model reply.
- Use an existing txt file.

Data format example:

```
Hi!
hello, how can I help you?

What is your name?
my name is guppy.
```

### Step 2: Train

1. Click **Start Training**
2. Choose the training data file and the model save path (default `model.pt`)
3. GPU toggle is on by default (if an NVIDIA GPU is available)
4. Keep the advanced parameters at their defaults if you are new
5. Click **Start Training**; logs scroll in real time

The model is saved automatically when training finishes.

### Step 3: Chat

1. Back to the main menu, click **Chat**
2. Select `model.pt` and click **Load**
3. Type a message and press Enter
4. Adjust temperature and top_k to control reply style

## Implementation

### Data processing

Training data is parsed as two-line pairs. Text is normalized by lowercasing, expanding contractions, and splitting punctuation. The tokenizer is WordLevel (word-level, not character-level); the vocabulary is built from word frequencies in the training data, and low-frequency words below a threshold are filtered out.

### Model

A 6-layer Transformer decoder, defaulting to 384 dimensions, 6 attention heads, and 1536 feed-forward dimensions, totaling roughly 11–19M parameters. It contains multi-head causal self-attention, feed-forward networks, residual connections, LayerNorm, token embeddings, and learnable position embeddings.

### Training

Autoregressive language modeling: predict the next token. Cross-entropy is computed only over the assistant reply; user input is masked out. Uses the AdamW optimizer, gradient clipping, warmup + cosine LR scheduling, gradient accumulation (for small VRAM), and FP16 mixed precision (GPU). Early stopping is based on validation loss, and the best checkpoint is saved automatically.

### Inference

After loading a checkpoint, the tokenizer and model are rebuilt. Generation starts from the `<|user|>` marker token by token; output begins after `<|assistant|>` and stops at `</s>`. Supports temperature sampling, top_k truncation, and repetition penalty.

## Files

| File | Description |
|---|---|
| `gui.py` | Main program, single file |
| `training_data.txt` | Default training data |
| `model.pt` | Default model file |

## Limitations

The model can learn the speaking style of its training data and give reasonable replies to phrasings it has seen. It cannot answer factual questions outside its training data and does not support multi-turn context. This is an educational project — the goal is to understand every step of a Transformer, not to replace a production LLM.
