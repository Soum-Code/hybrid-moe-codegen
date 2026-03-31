import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from config import Config
from model import HybridMoECodeGenerator
from dataset import get_dataloaders
from tqdm import tqdm
from turboquant import apply_turboquant_to_moe

def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup then cosine decay scheduler."""
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

import math

def train():
    config = Config()
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    train_loader, val_loader = get_dataloaders(config)
    
    model = HybridMoECodeGenerator(config).to(config.DEVICE)
    
    if config.USE_TURBOQUANT:
        print(f"Applying TurboQuant ({config.TURBOQUANT_BITS}-bit) to MoE experts...")
        model = apply_turboquant_to_moe(model, bits=config.TURBOQUANT_BITS)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    criterion = nn.CrossEntropyLoss(ignore_index=-100) 
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    
    total_steps = len(train_loader) * config.EPOCHS
    scheduler = get_lr_scheduler(optimizer, config.WARMUP_STEPS, total_steps)
    
    # Mixed precision — use torch.amp (modern API)
    # Enable BF16 for CPU if MODERN_CPU_AMP is on
    use_amp = config.MODERN_CPU_AMP or (config.DEVICE == "cuda")
    amp_device = "cuda" if config.DEVICE == "cuda" else "cpu"
    amp_dtype = torch.float16 if config.DEVICE == "cuda" else torch.bfloat16
    
    # GradScaler ONLY for float16 (cuda usually), BF16 (cpu/cuda) doesn't need it
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16)) if amp_device == "cuda" else None
    
    best_val_loss = float('inf')
    early_stop_counter = 0
    patience = 3
    training_log = []
    start_epoch = 0
    
    # Check for existing checkpoint to resume
    resume_path = os.path.join(config.CHECKPOINT_DIR, "resume_checkpoint.pt")
    checkpoint_to_load = resume_path if os.path.exists(resume_path) else config.BEST_MODEL_PATH
    
    if os.path.exists(checkpoint_to_load):
        try:
            checkpoint = torch.load(checkpoint_to_load, map_location=config.DEVICE, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch']
            start_step = checkpoint.get('step', -1) + 1
            best_val_loss = checkpoint.get('val_loss', float('inf'))
            
            print(f"Resuming from {os.path.basename(checkpoint_to_load)}: epoch {start_epoch+1}, batch {start_step}")
            
            # Load training log if exists
            if os.path.exists(config.TRAINING_LOG_PATH):
                with open(config.TRAINING_LOG_PATH, 'r') as f:
                    training_log = json.load(f)
                    
            # Update scheduler steps
            steps_to_skip = start_epoch * len(train_loader) + start_step
            for _ in range(steps_to_skip):
                scheduler.step()
        except Exception as e:
            print(f"Failed to load checkpoint for resume: {e}. Starting from scratch.")
            start_epoch = 0
            start_step = 0
    else:
        start_epoch = 0
        start_step = 0

    print(f"Starting training on {config.DEVICE} | AMP: {use_amp}")
    print(f"Epochs: {config.EPOCHS} | Batch size: {config.BATCH_SIZE} | LR: {config.LEARNING_RATE}")
    
    try:
        for epoch in range(start_epoch, config.EPOCHS):
            model.train()
            train_loss = 0.0
            epoch_ce_loss = 0.0
            epoch_aux_loss = 0.0
            
            train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS} [Train]")
            for step, batch in enumerate(train_pbar):
                # Skip batches if resuming mid-epoch
                if epoch == start_epoch and step < start_step:
                    continue
                    
                input_ids = batch["input_ids"].to(config.DEVICE)
                attention_mask = batch["attention_mask"].to(config.DEVICE)
                labels = batch["labels"].to(config.DEVICE)
                
                optimizer.zero_grad()
                
                if use_amp:
                    with torch.amp.autocast(amp_device, dtype=amp_dtype):
                        logits, aux_loss = model(input_ids, src_key_padding_mask=attention_mask)
                        ce_loss = criterion(logits.view(-1, config.VOCAB_SIZE), labels.view(-1))
                        loss = ce_loss + config.MOE_AUX_LOSS_COEF * aux_loss
                    
                    if scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                        optimizer.step()
                else:
                    logits, aux_loss = model(input_ids, src_key_padding_mask=attention_mask)
                    ce_loss = criterion(logits.view(-1, config.VOCAB_SIZE), labels.view(-1))
                    loss = ce_loss + config.MOE_AUX_LOSS_COEF * aux_loss
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                    optimizer.step()
                
                scheduler.step()
                
                train_loss += loss.item()
                epoch_ce_loss += ce_loss.item()
                epoch_aux_loss += aux_loss.item()
                current_lr = scheduler.get_last_lr()[0]
                train_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}', 
                    'ce': f'{ce_loss.item():.4f}',
                    'aux': f'{aux_loss.item():.4f}',
                    'lr': f'{current_lr:.6f}'
                })

                # Save intermediate checkpoint every 100 steps (more frequent for CPU)
                if (step + 1) % 100 == 0:
                    torch.save({
                        'epoch': epoch,
                        'step': step,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_loss': best_val_loss,
                        'config': {
                            'vocab_size': config.VOCAB_SIZE,
                            'd_model': config.D_MODEL,
                            'n_layers': config.N_LAYERS,
                            'n_heads': config.N_HEADS,
                        },
                    }, resume_path)
                
            avg_train_loss = train_loss / len(train_loader)
            avg_ce_loss = epoch_ce_loss / len(train_loader)
            avg_aux_loss = epoch_aux_loss / len(train_loader)
            
            # Validation Loop
            model.eval()
            val_loss = 0.0
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS} [Val]")
            with torch.no_grad():
                for batch in val_pbar:
                    input_ids = batch["input_ids"].to(config.DEVICE)
                    attention_mask = batch["attention_mask"].to(config.DEVICE)
                    labels = batch["labels"].to(config.DEVICE)
                    
                    logits, aux_loss = model(input_ids, src_key_padding_mask=attention_mask)
                    ce_loss = criterion(logits.view(-1, config.VOCAB_SIZE), labels.view(-1))
                    loss = ce_loss + config.MOE_AUX_LOSS_COEF * aux_loss
                        
                    val_loss += loss.item()
                    val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                    
            avg_val_loss = val_loss / max(len(val_loader), 1)
            
            print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} (CE: {avg_ce_loss:.4f}, Aux: {avg_aux_loss:.4f}) | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")
            
            # Log training metrics
            training_log.append({
                "epoch": epoch + 1,
                "train_loss": round(avg_train_loss, 4),
                "train_ce_loss": round(avg_ce_loss, 4),
                "train_aux_loss": round(avg_aux_loss, 4),
                "val_loss": round(avg_val_loss, 4),
                "learning_rate": round(current_lr, 8),
            })
            
            # Save training log after each epoch
            with open(config.TRAINING_LOG_PATH, 'w') as f:
                json.dump(training_log, f, indent=2)
            
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                early_stop_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'config': {
                        'vocab_size': config.VOCAB_SIZE,
                        'd_model': config.D_MODEL,
                        'n_layers': config.N_LAYERS,
                        'n_heads': config.N_HEADS,
                    },
                }, config.BEST_MODEL_PATH)
                print(f"Saved new best model with val loss {best_val_loss:.4f}")
                
            # Clean up intermediate checkpoint after each epoch
            if os.path.exists(resume_path):
                os.remove(resume_path)
                
            else:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    print("Early stopping triggered. Training stopped.")
                    break
    except KeyboardInterrupt:
        print("\n\nTraining paused by user. Saving current state...")
        torch.save({
            'epoch': epoch,
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': best_val_loss,
            'config': {
                'vocab_size': config.VOCAB_SIZE,
                'd_model': config.D_MODEL,
                'n_layers': config.N_LAYERS,
                'n_heads': config.N_HEADS,
            },
        }, resume_path)
        print(f"State saved! Progress: Epoch {epoch+1}, Batch {step+1}.")
        print(f"You can resume training later by running: python train.py")
        return
    
    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")
    print(f"Training log saved to {config.TRAINING_LOG_PATH}")

if __name__ == "__main__":
    train()
