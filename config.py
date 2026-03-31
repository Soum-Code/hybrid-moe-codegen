import os
import torch

class Config:
    # Model Architecture
    VOCAB_SIZE = 50304          # tiktoken GPT-2 vocab (50257 base + 2 special), padded to nearest 64
    D_MODEL = 512
    N_LAYERS = 12
    N_HEADS = 8
    D_FF = 2048
    MAX_SEQ_LEN = 256           # Reduced for CPU training feasibility
    DROPOUT = 0.1
    
    # MoE Settings
    NUM_EXPERTS = 8
    TOP_K_EXPERTS = 2
    MOE_AUX_LOSS_COEF = 0.01
    
    # Convolution Settings
    CONV_KERNEL_SIZE = 3
    
    # Tokenizer
    TOKENIZER_ENCODING = "gpt2"
    
    # Training
    BATCH_SIZE = 16             # Faster training with 16 batches (safely with BF16)
    EPOCHS = 3                  # Reduced from 5 for 20k dataset on CPU
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 0.01
    MAX_GRAD_NORM = 1.0
    WARMUP_STEPS = 1000         # Increased for larger dataset
    
    # Multi-language support
    LANGUAGES = ["python", "javascript", "go"]
    DATASET_SIZE = 3500         # Expanded per language (Total ~21,000 with augment)
    VAL_SIZE = 500              # Expanded validation size
    
    # Paths
    DATA_PATH = "data/"
    CHECKPOINT_DIR = "checkpoints/"
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    TRAINING_LOG_PATH = os.path.join(CHECKPOINT_DIR, "training_log.json")
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    MODERN_CPU_AMP = True       # Enable Bfloat16 for CPU speedup
    USE_TURBOQUANT = True       # Enable Online Vector Quantization
    TURBOQUANT_BITS = 4         # Bit-width for quantized training
