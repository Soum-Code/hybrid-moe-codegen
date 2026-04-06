import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer
from peft import PeftModel
from threading import Thread
from fastapi.responses import StreamingResponse
import os
import json

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import subprocess
import sys
import tempfile
import time

# Note: We no longer import Config or HybridMoECodeGenerator as the 266M model is removed.

app = FastAPI(
    title="AI Code Generator API (3B MoE-Upcycled)",
    description="Production-grade API for the 3-Billion Parameter Hybrid MoE code generation model with Atom of Thoughts reasoning.",
    version="3.0.0",
)

# Allow CORS for clean frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Route the UI natively over the API server
os.makedirs("static", exist_ok=True)
app.mount("/sys", StaticFiles(directory="static", html=True), name="static")

class GenerateRequest(BaseModel):
    instruction: str
    language: str = "python"
    max_tokens: int = 256
    strategy: str = "sample" 
    num_beams: int = 3
    temperature: float = 0.7
    top_k: int = 50

class CompleteRequest(BaseModel):
    partial_code: str
    language: str = "python"
    max_tokens: int = 150
    strategy: str = "greedy"
    temperature: float = 0.8
    top_k: int = 50

class ExecuteRequest(BaseModel):
    code: str

model = None
tokenizer = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

@app.on_event("startup")
def load_model():
    global model, tokenizer
    
    adapter_path = "./final_aot_moe_adapter"
    model_id = "Qwen/Qwen2.5-Coder-3B"
    
    print("============== 🚀 INITIALIZING 3B HYBRID ENGINE ==============")
    print(f"🧠 Assimilating the 3-Billion Parameter Backbone ({model_id})...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Device configuration for stability
        if torch.cuda.is_available():
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="auto",
                quantization_config=bnb_config
            )
        else:
            # On CPU, strictly use Float32 to avoid NaNs.
            # 3B in FP32 is ~12GB, which fits in 16GB RAM if we load carefully.
            print("🚀 CPU Safe Mode: Loading in Full Float32 Precision...")
            base_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                device_map="cpu",
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True
            )
        
        if os.path.exists(adapter_path):
            print(f"🧬 Patching AoT-MoE Adapter from {adapter_path}...")
            model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            print("⚠️ Adapter not found. Running base 3B model (Native Mode).")
            model = base_model
            
        model.eval()
        print("✅ 3B Engine is Live & API is ready!")
    except Exception as e:
        print(f"❌ FAILED TO LOAD 3B ENGINE: {str(e)}")

@app.post("/generate")
def generate_code(request: GenerateRequest):
    """Generate code from a natural language instruction."""
    if not request.instruction:
        raise HTTPException(status_code=400, detail="Instruction cannot be empty")
        
    global model, tokenizer
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # AoT (Atom of Thoughts) Prompt Initialization
        reasoning_prompt = f"<atom>"
        
        inputs = tokenizer(reasoning_prompt, return_tensors="pt").to(DEVICE)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        
        generation_kwargs = dict(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=request.max_tokens,
            do_sample=request.strategy == "sample", 
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
            use_cache=True,
            streamer=streamer,
            temperature=request.temperature if request.strategy == "sample" else None,
            top_k=request.top_k if request.strategy == "sample" else None,
        )
        
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()
        
        def generate():
            # Neural Heartbeat: Send a tiny pulse to keep the connection alive
            yield " " 
            for new_text in streamer:
                yield new_text
        
        return StreamingResponse(generate(), media_type="text/plain")
    except Exception as e:
        print(f"ERROR DURING STREAMING: {str(e)}")
        raise HTTPException(status_code=500, detail=f"3B Engine Stability Error: {str(e)}")

@app.post("/complete")
def complete_code(request: CompleteRequest):
    """Complete partial code."""
    if not request.partial_code:
        raise HTTPException(status_code=400, detail="Partial code cannot be empty")
    
    global model, tokenizer
    inputs = tokenizer(request.partial_code, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            do_sample=request.strategy == "sample",
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    completed_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    return {
        "partial_code": request.partial_code,
        "language": request.language,
        "completed_code": completed_text,
    }

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_loaded": model is not None,
        "backbone": "Qwen2.5-Coder-3B",
        "parameters": "3.0 Billion",
    }

@app.get("/training-log")
def get_training_log():
    # Attempt to read the AoT training log if it exists
    log_path = "./final_aot_moe_adapter/trainer_state.json"
    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            return json.load(f)
    return {"message": "AoT Training metadata not found in adapter folder."}

@app.post("/execute")
def execute_code(request: ExecuteRequest):
    """Execute code in a temporary subprocess sandbox."""
    if not request.code:
        raise HTTPException(status_code=400, detail="Code cannot be empty")
    
    # We use a temporary file to run the code
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode='w', encoding='utf-8') as f:
        f.write(request.code)
        tmp_path = f.name
        
    try:
        # Run with a 5-second timeout
        start_time = time.time()
        process = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=5
        )
        duration = time.time() - start_time
        
        status = "success" if process.returncode == 0 else "error"
        output = process.stdout if process.returncode == 0 else process.stderr
        
        if not output:
            output = "Execution completed with no output."
            
        return {
            "output": output,
            "status": status,
            "duration": f"{duration:.2f}s"
        }
    except subprocess.TimeoutExpired:
        return {
            "output": "Execution Timed Out (5s limit exceeded).",
            "status": "error"
        }
    except Exception as e:
        return {
            "output": f"Internal Sandbox Error: {str(e)}",
            "status": "error"
        }
    finally:
        # Cleanup
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.get("/evaluate")
def get_evaluation_metrics():
    """Return model performance metrics."""
    # Since live evaluation is expensive, we return 'not ready' to match UI expectation.
    # The UI handles the 'message' key if metrics aren't present.
    return {
        "status": "eval_not_ready",
        "message": "Evaluation data not ready. Run evaluate.py manually to generate metrics.",
        "bleu_score": None, # Returning None so UI logic doesn't crash but shows '---' or similar
        "exact_match": None,
        "character_error_rate": None,
        "token_f1": None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
