import torch
import torch.nn as nn
import math
import torch.nn.functional as F

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=2048):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x, seq_len):
        t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb

def apply_rotary_pos_emb(x, sincos):
    sin, cos = sincos.sin(), sincos.cos()
    x1, x2 = x.chunk(2, dim=-1)
    x_rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (x_rot * sin)

class CausalConv1d(nn.Module):
    def __init__(self, channels, kernel_size):
        super().__init__()
        self.padding = kernel_size - 1
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=self.padding, groups=channels)

    def forward(self, x):
        # x: (batch, seq, channels) -> (batch, channels, seq)
        x = x.transpose(1, 2)
        x = self.conv(x)
        # remove padding to keep it causal
        if self.padding > 0:
            x = x[:, :, :-self.padding]
        x = x.transpose(1, 2)
        return x

class SparseMoE(nn.Module):
    def __init__(self, d_model, d_ff, num_experts, top_k, dropout=0.0):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_experts)
        ])
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        batch, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)
        
        router_logits = self.router(x_flat)
        routing_weights = F.softmax(router_logits, dim=-1)
        
        # Load balancing auxiliary loss
        expert_mask = F.one_hot(torch.argmax(routing_weights, dim=-1), num_classes=self.num_experts).float()
        tokens_per_expert = expert_mask.mean(dim=0)
        router_prob_per_expert = routing_weights.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(tokens_per_expert * router_prob_per_expert)

        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        
        final_output = torch.zeros_like(x_flat)
        
        for i in range(self.num_experts):
            expert_mask_i = (selected_experts == i)
            if not expert_mask_i.any():
                continue
            
            token_indices, k_indices = torch.where(expert_mask_i)
            expert_inputs = x_flat[token_indices]
            expert_outputs = self.experts[i](expert_inputs)
            
            expert_weights = routing_weights[token_indices, k_indices].unsqueeze(-1)
            final_output[token_indices] += expert_outputs * expert_weights
            
        final_output = self.dropout(final_output)
        final_output = final_output.view(batch, seq_len, d_model)
        return final_output, aux_loss

class HybridAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        
    def forward(self, x, rope_emb, attn_mask=None, key_padding_mask=None):
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        
        q = apply_rotary_pos_emb(q, rope_emb)
        k = apply_rotary_pos_emb(k, rope_emb)
        
        q = q.transpose(1, 2)  # (B, heads, seq, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Build float additive mask for SDPA
        # Start with causal mask if provided
        use_causal = (key_padding_mask is None) and (attn_mask is not None)
        
        if use_causal:
            # Use SDPA's built-in causal masking (fastest path)
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True
            )
        else:
            # Build combined float mask for padding + causal
            float_mask = torch.zeros(seq_len, seq_len, device=x.device, dtype=q.dtype)
            if attn_mask is not None:
                # attn_mask is bool: True = masked position
                float_mask = float_mask.masked_fill(attn_mask, float('-inf'))
            
            if key_padding_mask is not None:
                # key_padding_mask: (B, seq) where 0 = pad
                pad_mask = (key_padding_mask == 0).unsqueeze(1).unsqueeze(2)  # (B,1,1,seq)
                float_mask = float_mask.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
                float_mask = float_mask.masked_fill(pad_mask, float('-inf'))

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=float_mask if float_mask.dim() == 4 else float_mask.unsqueeze(0).unsqueeze(0),
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=False
            )
        
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.output_dropout(self.o_proj(out))

class HybridTransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.D_MODEL)
        self.attn = HybridAttention(config.D_MODEL, config.N_HEADS, config.DROPOUT)
        
        self.ln_2 = nn.LayerNorm(config.D_MODEL)
        self.conv = CausalConv1d(config.D_MODEL, config.CONV_KERNEL_SIZE)
        
        self.ln_3 = nn.LayerNorm(config.D_MODEL)
        self.moe = SparseMoE(config.D_MODEL, config.D_FF, config.NUM_EXPERTS, config.TOP_K_EXPERTS, config.DROPOUT)
        
    def forward(self, x, rope_emb, attn_mask=None, key_padding_mask=None):
        out = self.attn(self.ln_1(x), rope_emb, attn_mask, key_padding_mask)
        x = x + out
        
        out = self.conv(self.ln_2(x))
        x = x + out
        
        out, aux_loss = self.moe(self.ln_3(x))
        x = x + out
        
        return x, aux_loss

class HybridMoECodeGenerator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.d_model = config.D_MODEL
        self.vocab_size = config.VOCAB_SIZE
        
        self.embedding = nn.Embedding(config.VOCAB_SIZE, config.D_MODEL)
        self.embed_dropout = nn.Dropout(config.DROPOUT)
        self.rope = RotaryPositionalEmbedding(config.D_MODEL // config.N_HEADS, config.MAX_SEQ_LEN)
        
        self.layers = nn.ModuleList([
            HybridTransformerBlock(config) for _ in range(config.N_LAYERS)
        ])
        
        self.layer_norm = nn.LayerNorm(config.D_MODEL)
        self.output_projection = nn.Linear(config.D_MODEL, config.VOCAB_SIZE)
        
    def generate_square_subsequent_mask(self, sz, device):
        mask = torch.triu(torch.ones(sz, sz, device=device)) == 1
        return mask.transpose(0, 1) == False

    def forward(self, input_ids, src_key_padding_mask=None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = self.embed_dropout(x)
        rope_emb = self.rope(x, seq_len).unsqueeze(0).unsqueeze(2) 
        
        attn_mask = self.generate_square_subsequent_mask(seq_len, device)
        
        total_aux_loss = 0.0
        
        for layer in self.layers:
            x, aux_loss = layer(x, rope_emb, attn_mask, src_key_padding_mask)
            total_aux_loss += aux_loss
            
        x = self.layer_norm(x)
        logits = self.output_projection(x)
        
        return logits, total_aux_loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=50, strategy="sample", num_beams=3, temperature=1.0, top_k=0, eos_token_id=None):
        self.eval()
        
        if strategy == "beam_search":
            return self._beam_search(input_ids, max_new_tokens, num_beams, eos_token_id)
            
        for _ in range(max_new_tokens):
            logits, _ = self(input_ids)
            next_token_logits = logits[:, -1, :] / temperature
            
            if strategy == "greedy":
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else: # sample
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = float('-inf')
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop on EOS token
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break
            
        return input_ids

    def _beam_search(self, input_ids, max_new_tokens, num_beams, eos_token_id=None):
        batch_size = input_ids.shape[0]
        
        # Simple beam search for batch size 1
        beams = [(0.0, input_ids[0].unsqueeze(0))]
        
        for _ in range(max_new_tokens):
            new_beams = []
            for score, seq in beams:
                logits, _ = self(seq)
                log_probs = F.log_softmax(logits[:, -1, :], dim=-1)
                topk_log_probs, topk_indices = torch.topk(log_probs, num_beams, dim=-1)
                
                for i in range(num_beams):
                    new_score = score + topk_log_probs[0, i].item()
                    new_seq = torch.cat([seq, topk_indices[0, i].unsqueeze(0).unsqueeze(0)], dim=1)
                    new_beams.append((new_score, new_seq))
            
            new_beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:num_beams]
            beams = new_beams
            
            # Stop if best beam ends with EOS
            if eos_token_id is not None:
                best_seq = beams[0][1]
                if best_seq[0, -1].item() == eos_token_id:
                    break
            
        # Return the sequence with the highest score
        return beams[0][1]
