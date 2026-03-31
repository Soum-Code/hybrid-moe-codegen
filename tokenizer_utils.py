"""
Tokenizer utilities wrapping tiktoken for BPE tokenization.
Uses GPT-2 encoding with custom special tokens for code generation.
"""
import tiktoken

# Special token strings — constructed to avoid markup parsing issues
PAD_TOKEN = "<|pad|>"
SEP_TOKEN = "<|sep|>"
# The standard tiktoken end-of-text token
EOS_TOKEN = "<|" + "endoftext" + "|>"

_tokenizer = None
_special_token_ids = None


def get_tokenizer():
    """Get or create the singleton tiktoken tokenizer with special tokens."""
    global _tokenizer, _special_token_ids

    if _tokenizer is not None:
        return _tokenizer, _special_token_ids

    base_enc = tiktoken.get_encoding("gpt2")
    base_vocab_size = base_enc.n_vocab  # 50257

    # Add custom special tokens beyond the base vocabulary
    special_tokens = {
        PAD_TOKEN: base_vocab_size,
        SEP_TOKEN: base_vocab_size + 1,
    }

    _tokenizer = tiktoken.Encoding(
        name="code_gen_gpt2",
        pat_str=base_enc._pat_str,
        mergeable_ranks=base_enc._mergeable_ranks,
        special_tokens={**base_enc._special_tokens, **special_tokens},
    )

    _special_token_ids = {
        "pad_id": special_tokens[PAD_TOKEN],
        "sep_id": special_tokens[SEP_TOKEN],
        "eos_id": base_enc._special_tokens[EOS_TOKEN],
    }

    return _tokenizer, _special_token_ids


def encode(text, add_eos=False):
    """Encode text to token IDs using BPE."""
    enc, special = get_tokenizer()
    tokens = enc.encode(text, allowed_special="all")
    if add_eos:
        tokens.append(special["eos_id"])
    return tokens


def decode(token_ids):
    """Decode token IDs back to text, filtering out PAD tokens."""
    enc, special = get_tokenizer()
    # Filter out padding tokens before decoding
    filtered = [t for t in token_ids if t != special["pad_id"]]
    return enc.decode(filtered)


def encode_instruction_code(instruction, code, max_seq_len=256, mode="instruction"):
    """
    Encode an instruction-code pair for training.

    Args:
        instruction: The natural language instruction or partial code (for completion mode)
        code: The target code
        max_seq_len: Maximum sequence length
        mode: 'instruction' or 'completion'

    Returns:
        dict with input_ids, attention_mask, labels tensors
    """
    enc, special = get_tokenizer()

    if mode == "instruction":
        # Format: instruction <SEP> code <EOS>
        text = instruction + " " + SEP_TOKEN + " " + code
    else:
        # Completion mode: partial_code <SEP> full_code <EOS>
        text = instruction + " " + SEP_TOKEN + " " + code

    tokens = enc.encode(text, allowed_special="all")
    tokens.append(special["eos_id"])

    # Truncate if too long
    if len(tokens) > max_seq_len:
        tokens = tokens[:max_seq_len]

    seq_len = len(tokens)
    pad_len = max_seq_len - seq_len

    input_ids = tokens + [special["pad_id"]] * pad_len
    attention_mask = [1] * seq_len + [0] * pad_len
    # Labels: shifted by 1 (next-token prediction), padded positions = -100 (ignored by CrossEntropyLoss)
    labels = tokens[1:] + [special["pad_id"]] + [-100] * pad_len
    # Also mask padding in labels
    labels = [l if l != special["pad_id"] else -100 for l in labels]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def get_vocab_size():
    """Return total vocab size including special tokens, padded to nearest 64."""
    _, special = get_tokenizer()
    raw_size = max(special.values()) + 1
    # Pad to nearest multiple of 64 for GPU efficiency
    return ((raw_size + 63) // 64) * 64


if __name__ == "__main__":
    # Quick sanity check
    enc, special = get_tokenizer()
    print(f"Vocab size: {get_vocab_size()}")
    print(f"Special tokens: {special}")

    test_text = "def hello():\n    print('Hello, World!')"
    tokens = encode(test_text)
    decoded = decode(tokens)
    print(f"\nOriginal:  {test_text}")
    print(f"Tokens:    {tokens[:20]}... ({len(tokens)} total)")
    print(f"Decoded:   {decoded}")
    print(f"Roundtrip: {'PASS' if decoded == test_text else 'FAIL'}")
