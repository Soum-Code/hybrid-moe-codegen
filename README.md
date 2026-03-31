# Hybrid MoE Code Generator (265M Parameters)

This project implements a state-of-the-art **Hybrid Conv-Transformer Model** with **Sparse Mixture of Experts (MoE)** and **TurboQuant** quantization for efficient AI code generation.

## 🧠 Model Architecture (v2)
The model uses a deep 12-layer architecture specifically optimized for code syntax and logic:
- **12 Transformer Layers**: Doubled depth for better reasoning and long-range dependency capture.
- **Sparse Mixture of Experts (MoE)**: 
  - **8 Experts** per layer (Top-2 routing).
  - Roughly **265 Million total parameters**.
  - Specialized experts for different programming languages and syntax structures.
- **TurboQuant (4-bit)**: Online Vector Quantization within MoE experts to reduce memory footprint and speed up CPU inference.
- **Rotary Positional Embeddings (RoPE)**: Enhanced relative positioning for long code blocks.
- **Causal Local 1D Convolutions**: Interleaved depthwise convolutions to capture local syntax patterns.
- **BPE Tokenization**: Powered by `tiktoken` (GPT-2 encoding) with a 50,304 vocab size.

## ✨ High-Performance Features
- **Modern CPU AMP**: Uses **Bfloat16** mixed precision on CPU for significant speedups without accuracy loss.
- **TurboQuant Integration**: 4-bit quantized training and inference for MoE layers.
- **Multi-Language Support**: Pre-configured for Python, JavaScript, and Go.
- **Training Resilience**: Automatic periodic checkpointing every 100 steps to prevent data loss.
- **Advanced Decoding**: Supports Greedy, Top-K, Temperature sampling, and Beam Search.

## 📂 File Structure
- `model.py`: Core architecture (RoPE, MoE, Hybrid Blocks).
- `turboquant.py`: Implementation of 4-bit Online Vector Quantization.
- `config.py`: Centralized hyperparameters and feature flags.
- `tokenizer_utils.py`: Tiktoken wrapper with custom special tokens.
- `train.py`: High-performance training loop with AMP and Resilience.
- `api.py`: FastAPI backend for remote generation.
- `app.py`: Streamlit dashboard for interactive testing and monitoring.

## 🚀 Getting Started

### 1. Requirements
```bash
pip install -r requirements.txt
```

### 2. Training
```bash
python train.py
```
*Note: Training will automatically use Bfloat16 on modern CPUs.*

### 3. Web Dashboard
```bash
streamlit run app.py
```

## 🛠️ Configuration Defaults

| Parameter | Value |
|---|---|
| `VOCAB_SIZE` | 50,304 |
| `D_MODEL` | 512 |
| `N_LAYERS` | 12 |
| `NUM_EXPERTS` | 8 |
| `TOP_K_EXPERTS` | 2 |
| `BATCH_SIZE` | 16 |
| `MODERN_CPU_AMP` | Enabled (BF16) |
| `USE_TURBOQUANT` | Enabled (4-bit) |

---
*Developed by Soum-Code*
