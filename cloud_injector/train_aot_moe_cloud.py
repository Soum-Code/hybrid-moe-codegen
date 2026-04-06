import os
import sys
import subprocess
import json

# ============================================================
# STAGE 1: HARDWARE-ADAPTIVE RELOAD (Version 18 - Critical Patch)
# Fixed Syntax error in uninstall command.
# ============================================================
if not os.path.exists("./env_ready.lock"):
    print("=== ENVIRONMENT HARDWARE ANALYSIS ===")
    try:
        gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
        print(f"Detected GPU: {gpu_info}")
    except:
        gpu_info = "unknown"

    print("WARNING: Performing No-Cache Clean Reinstall...")
    # FIX: Added quotes to package names
    subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"])
    
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "torch==2.3.0", "torchvision==0.18.0", "torchaudio==2.3.0", 
        "--index-url", "https://download.pytorch.org/whl/cu121"])
    
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "transformers>=4.40.0", "peft>=0.10.0", "accelerate>=0.29.0", "datasets"])
    
    open("./env_ready.lock", "w").close()
    print("=== REBOOTING KERNEL TO LOAD NEW STABLE DRIVER STACK ===")
    os.execv(sys.executable, [sys.executable] + sys.argv)

# ============================================================
# STAGE 2: Training Logic (AoT Dataset Boost)
# ============================================================
import torch

# SURGICAL PATCH: Fix torch.is_autocast_enabled signature for Python 3.12 compatibility
orig_is_autocast_enabled = torch.is_autocast_enabled
def patched_is_autocast_enabled(*args, **kwargs):
    return orig_is_autocast_enabled()
torch.is_autocast_enabled = patched_is_autocast_enabled

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType

def generate_aot_sequence(code_snippet):
    """
    Synthesize 'Atom of Thoughts' (AoT) reasoning structures.
    Direct alignment with project requirements.
    """
    atoms = []
    
    # Atom 1: Linguistic/Domain Analysis
    if "import torch" in code_snippet or "import tensorflow" in code_snippet:
        atoms.append("<atom>Identify domain: Deep Learning / Tensor computations.</atom>")
    elif "def " in code_snippet:
        atoms.append("<atom>Identify domain: Functional definition.</atom>")
    else:
        atoms.append("<atom>Identify domain: Standard imperative scripting.</atom>")
        
    # Atom 2: Structural Planning
    if "for " in code_snippet or "while " in code_snippet:
        atoms.append("<atom>Structural requirement: Implement iterative loop matrix.</atom>")
        atoms.append("<atom>Optimize complexity: Check for potential list comprehensions.</atom>")
        
    if "class " in code_snippet:
        atoms.append("<atom>Architecture: Define Object-Oriented class structure.</atom>")
        
    atoms.append("<atom>Synthesize exact syntax mapping.</atom>")
    
    aot_sequence = "".join(atoms) + "\n<execution>\n" + code_snippet + "\n</execution>"
    return aot_sequence

def build_tokenized_dataset(tokenizer, num_samples=2500):
    print(f"Building {num_samples} High-Quality AoT Reasoning Samples (Version 18)...")
    ds = load_dataset("codeparrot/codeparrot-clean-train", split="train", streaming=True)
    
    tokenized_samples = []
    count = 0
    skipped = 0
    
    try:
        for row in ds:
            code = row["content"]
            if not code:
                skipped += 1
                continue
            
            # Loosened filters (Version 18): 100 to 2500 chars (broader scope)
            if len(code) > 2500 or len(code) < 100:
                skipped += 1
                continue
            
            full_text = generate_aot_sequence(code)
            
            tokens = tokenizer(
                full_text,
                truncation=True,
                max_length=512,
                padding=False,
                return_tensors=None
            )
            tokenized_samples.append(tokens)
            
            count += 1
            if count % 100 == 0:
                print(f"Encoded {count} samples... (Skipped {skipped} irrelevant files)")
            
            if count >= num_samples:
                break
    except Exception as e:
        print(f"Stream interrupted: {e}. Proceeding with collected {count} samples.")
        
    print(f"AoT Dataset Boost COMPLETE: {len(tokenized_samples)} samples ready.")
    return tokenized_samples

def train():
    MODEL_ID = "Qwen/Qwen2.5-Coder-3B"
    print(f"Initializing {MODEL_ID} (Version 18 - Healthy AoT Run)...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # 1. Prepare Large-Scale AoT Data
    train_data = build_tokenized_dataset(tokenizer, 2500)

    # 2. Load Model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "gate_proj", "up_proj"]
    )
    model = get_peft_model(model, lora_config)
    
    os.environ["WANDB_DISABLED"] = "true"
    
    # 3. Training Config (Healthy steps: ~312 steps)
    args = TrainingArguments(
        output_dir="./adapter",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        num_train_epochs=1,
        save_strategy="no",
        optim="adamw_torch",
        fp16=True,
        logging_steps=10,
        report_to="none",
    )

    # 4. Use Baseline Trainer for absolute stability
    trainer = Trainer(
        model=model,
        train_dataset=train_data,
        args=args,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print(f"Starting Training Version 18 (312+ Steps Expected)...")
    trainer.train()

    print("Saving High-Quality AoT Adapter...")
    trainer.model.save_pretrained("./final_aot_moe_adapter")
    tokenizer.save_pretrained("./final_aot_moe_adapter")
    print("DONE.")

if __name__ == "__main__":
    train()
