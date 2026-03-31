"""
Evaluation metrics for the code generation model.
Supports BLEU score, exact match, and character error rate.
"""
import json
import torch
from collections import Counter
import math


def compute_bleu(reference, hypothesis, max_n=4):
    """
    Compute BLEU score between reference and hypothesis strings.
    Uses a simplified BLEU implementation without external dependencies.
    
    Args:
        reference: Reference string (ground truth code)
        hypothesis: Hypothesis string (generated code)
        max_n: Maximum n-gram order (default: 4 for BLEU-4)
    
    Returns:
        BLEU score (float between 0 and 1)
    """
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    
    if len(hyp_tokens) == 0:
        return 0.0
    
    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(hyp_tokens), 1)))
    
    # N-gram precision scores
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter()
        hyp_ngrams = Counter()
        
        for i in range(len(ref_tokens) - n + 1):
            ref_ngrams[tuple(ref_tokens[i:i+n])] += 1
        for i in range(len(hyp_tokens) - n + 1):
            hyp_ngrams[tuple(hyp_tokens[i:i+n])] += 1
        
        # Clipped counts
        clipped = 0
        total = 0
        for ngram, count in hyp_ngrams.items():
            clipped += min(count, ref_ngrams.get(ngram, 0))
            total += count
        
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped / total)
    
    # Geometric mean of precisions (smoothed)
    if any(p == 0 for p in precisions):
        # Add-1 smoothing for zero precisions
        precisions = [p if p > 0 else 1e-10 for p in precisions]
    
    log_avg = sum(math.log(p) for p in precisions) / max_n
    bleu = bp * math.exp(log_avg)
    
    return bleu


def compute_exact_match(reference, hypothesis):
    """Check if generated code exactly matches the reference."""
    return 1.0 if reference.strip() == hypothesis.strip() else 0.0


def compute_character_error_rate(reference, hypothesis):
    """
    Compute Character Error Rate (CER) using edit distance.
    Lower is better. 0.0 = perfect match.
    """
    ref = reference.strip()
    hyp = hypothesis.strip()
    
    if len(ref) == 0:
        return 1.0 if len(hyp) > 0 else 0.0
    
    # Use dynamic programming for edit distance
    d = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    
    for i in range(len(ref) + 1):
        d[i][0] = i
    for j in range(len(hyp) + 1):
        d[0][j] = j
        
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            d[i][j] = min(
                d[i-1][j] + 1,      # deletion
                d[i][j-1] + 1,      # insertion
                d[i-1][j-1] + cost   # substitution
            )
    
    return d[len(ref)][len(hyp)] / len(ref)


def compute_code_similarity(reference, hypothesis):
    """
    Token-level F1 score between reference and hypothesis code.
    Good for partial matches.
    """
    ref_tokens = set(reference.split())
    hyp_tokens = set(hypothesis.split())
    
    if len(ref_tokens) == 0 and len(hyp_tokens) == 0:
        return 1.0
    if len(ref_tokens) == 0 or len(hyp_tokens) == 0:
        return 0.0
    
    common = ref_tokens & hyp_tokens
    precision = len(common) / len(hyp_tokens)
    recall = len(common) / len(ref_tokens)
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def evaluate_model(model, val_loader, config, max_samples=50, max_gen_tokens=100):
    """
    Evaluate the model on a validation set.
    
    Args:
        model: The code generation model
        val_loader: Validation DataLoader
        config: Config object
        max_samples: Maximum number of samples to evaluate
        max_gen_tokens: Maximum tokens to generate per sample
        
    Returns:
        Dict with aggregated metrics
    """
    from tokenizer_utils import decode, get_tokenizer, SEP_TOKEN
    
    _, special = get_tokenizer()
    
    model.eval()
    
    all_bleu = []
    all_exact = []
    all_cer = []
    all_f1 = []
    samples_evaluated = 0
    
    with torch.no_grad():
        for batch in val_loader:
            if samples_evaluated >= max_samples:
                break
                
            input_ids = batch["input_ids"].to(config.DEVICE)
            labels = batch["labels"]
            
            for i in range(input_ids.shape[0]):
                if samples_evaluated >= max_samples:
                    break
                
                # Find where <SEP> token is to split instruction from code
                single_input = input_ids[i].unsqueeze(0)
                
                # Get the full reference text from labels
                ref_ids = labels[i].tolist()
                ref_ids = [t for t in ref_ids if t >= 0]  # Remove -100 padding
                reference = decode(ref_ids)
                
                # Generate from the model
                output_ids = model.generate(
                    single_input, 
                    max_new_tokens=max_gen_tokens,
                    strategy="greedy",
                    eos_token_id=special["eos_id"]
                )
                
                gen_ids = output_ids[0][single_input.shape[1]:].cpu().tolist()
                hypothesis = decode(gen_ids)
                
                if reference.strip() and hypothesis.strip():
                    all_bleu.append(compute_bleu(reference, hypothesis))
                    all_exact.append(compute_exact_match(reference, hypothesis))
                    all_cer.append(compute_character_error_rate(reference, hypothesis))
                    all_f1.append(compute_code_similarity(reference, hypothesis))
                
                samples_evaluated += 1
    
    results = {
        "num_samples": samples_evaluated,
        "bleu_score": round(sum(all_bleu) / max(len(all_bleu), 1), 4),
        "exact_match": round(sum(all_exact) / max(len(all_exact), 1), 4),
        "character_error_rate": round(sum(all_cer) / max(len(all_cer), 1), 4),
        "token_f1": round(sum(all_f1) / max(len(all_f1), 1), 4),
    }
    
    return results


def evaluate_from_checkpoint(checkpoint_path=None):
    """Standalone evaluation from a saved checkpoint."""
    from config import Config
    from model import HybridMoECodeGenerator
    from dataset import get_dataloaders
    
    config = Config()
    if checkpoint_path is None:
        checkpoint_path = config.BEST_MODEL_PATH
    
    model = HybridMoECodeGenerator(config).to(config.DEVICE)
    
    import os
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"Warning: No checkpoint found at {checkpoint_path}, evaluating untrained model")
    
    _, val_loader = get_dataloaders(config)
    
    print("Running evaluation...")
    results = evaluate_model(model, val_loader, config)
    
    print(f"\n{'='*40}")
    print(f"Evaluation Results ({results['num_samples']} samples)")
    print(f"{'='*40}")
    print(f"  BLEU Score:           {results['bleu_score']:.4f}")
    print(f"  Exact Match:          {results['exact_match']:.4f}")
    print(f"  Character Error Rate: {results['character_error_rate']:.4f}")
    print(f"  Token F1 Score:       {results['token_f1']:.4f}")
    
    return results


if __name__ == "__main__":
    evaluate_from_checkpoint()
