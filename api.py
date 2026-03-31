import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from config import Config
from model import HybridMoECodeGenerator
from tokenizer_utils import encode, decode, get_tokenizer, SEP_TOKEN
import os
import json

app = FastAPI(
    title="AI Code Generator API (Hybrid MoE)",
    description="API for Hybrid Conv-Transformer code generation model with multi-language support",
    version="3.0.0",
)


class GenerateRequest(BaseModel):
    instruction: str
    language: str = "python"
    max_tokens: int = 100
    strategy: str = "sample"  # "greedy", "beam_search", "sample"
    num_beams: int = 3
    temperature: float = 0.8
    top_k: int = 50


class CompleteRequest(BaseModel):
    partial_code: str
    language: str = "python"
    max_tokens: int = 100
    strategy: str = "greedy"
    temperature: float = 0.8
    top_k: int = 50


model = None
config = Config()
special_tokens = None


@app.on_event("startup")
def load_model():
    global model, special_tokens
    _, special_tokens = get_tokenizer()
    
    model = HybridMoECodeGenerator(config)
    if os.path.exists(config.BEST_MODEL_PATH):
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model weights from checkpoint (epoch {checkpoint.get('epoch', '?')})")
    else:
        print("Warning: No checkpoint found, using untrained Hybrid MoE model.")
    model.to(config.DEVICE)
    model.eval()


@app.post("/generate")
def generate_code(request: GenerateRequest):
    """Generate code from a natural language instruction."""
    if not request.instruction:
        raise HTTPException(status_code=400, detail="Instruction cannot be empty")
    
    # Format: [LANGUAGE] instruction <SEP>
    input_text = f"[{request.language.upper()}] {request.instruction} {SEP_TOKEN} "
    input_ids = torch.tensor([encode(input_text)], dtype=torch.long).to(config.DEVICE)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=request.max_tokens,
            strategy=request.strategy,
            num_beams=request.num_beams,
            temperature=request.temperature,
            top_k=request.top_k,
            eos_token_id=special_tokens["eos_id"],
        )
    
    generated_ids = output_ids[0][input_ids.shape[1]:].cpu().numpy().tolist()
    generated_text = decode(generated_ids)
    
    return {
        "instruction": request.instruction,
        "language": request.language,
        "strategy": request.strategy,
        "generated_code": generated_text,
    }


@app.post("/complete")
def complete_code(request: CompleteRequest):
    """Complete partial code."""
    if not request.partial_code:
        raise HTTPException(status_code=400, detail="Partial code cannot be empty")
    
    # Format: [LANGUAGE] Complete this code <SEP> partial_code
    input_text = f"[{request.language.upper()}] Complete this code {SEP_TOKEN} {request.partial_code}"
    input_ids = torch.tensor([encode(input_text)], dtype=torch.long).to(config.DEVICE)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=request.max_tokens,
            strategy=request.strategy,
            temperature=request.temperature,
            top_k=request.top_k,
            eos_token_id=special_tokens["eos_id"],
        )
    
    generated_ids = output_ids[0][input_ids.shape[1]:].cpu().numpy().tolist()
    completed_text = request.partial_code + decode(generated_ids)
    
    return {
        "partial_code": request.partial_code,
        "language": request.language,
        "completed_code": completed_text,
    }


@app.get("/evaluate")
def get_evaluation():
    """Return evaluation metrics if available."""
    metrics_path = os.path.join(config.CHECKPOINT_DIR, "eval_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    
    return {"message": "No evaluation results found. Run `python evaluate.py` first."}


@app.get("/training-log")
def get_training_log():
    """Return training loss history."""
    if os.path.exists(config.TRAINING_LOG_PATH):
        with open(config.TRAINING_LOG_PATH, 'r') as f:
            return json.load(f)
    return {"message": "No training log found. Train the model first."}


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": config.DEVICE,
        "model_loaded": model is not None,
        "vocab_size": config.VOCAB_SIZE,
        "languages": config.LANGUAGES,
    }
