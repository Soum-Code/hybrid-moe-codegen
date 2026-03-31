"""
Unit tests for the Hybrid MoE Code Generator.
Run with: python -m pytest test_model.py -v
"""
import torch
import pytest
from config import Config


@pytest.fixture
def config():
    """Create a small config for fast testing."""
    cfg = Config()
    cfg.VOCAB_SIZE = 50304
    cfg.D_MODEL = 64
    cfg.N_LAYERS = 2
    cfg.N_HEADS = 4
    cfg.D_FF = 128
    cfg.MAX_SEQ_LEN = 32
    cfg.NUM_EXPERTS = 2
    cfg.TOP_K_EXPERTS = 1
    cfg.DROPOUT = 0.0  # Disable dropout for deterministic tests
    cfg.BATCH_SIZE = 2
    cfg.DEVICE = "cpu"
    return cfg


# ==================== Tokenizer Tests ====================

class TestTokenizer:
    def test_roundtrip(self):
        """Encode then decode should return original text."""
        from tokenizer_utils import encode, decode
        text = "def hello():\n    return 42"
        tokens = encode(text)
        result = decode(tokens)
        assert result == text

    def test_special_tokens(self):
        """Special tokens should have valid IDs."""
        from tokenizer_utils import get_tokenizer
        _, special = get_tokenizer()
        assert "pad_id" in special
        assert "sep_id" in special
        assert "eos_id" in special
        assert special["pad_id"] != special["sep_id"]
        assert special["pad_id"] != special["eos_id"]

    def test_encode_instruction_code(self):
        """Encoding instruction-code pairs should produce valid tensors."""
        from tokenizer_utils import encode_instruction_code
        result = encode_instruction_code(
            "Add two numbers", "def add(a, b): return a + b", max_seq_len=64
        )
        assert len(result["input_ids"]) == 64
        assert len(result["attention_mask"]) == 64
        assert len(result["labels"]) == 64
        # Attention mask should have 1s followed by 0s
        ones_count = sum(1 for x in result["attention_mask"] if x == 1)
        assert ones_count > 0

    def test_vocab_size(self):
        """Vocab size should be padded to multiple of 64."""
        from tokenizer_utils import get_vocab_size
        vs = get_vocab_size()
        assert vs % 64 == 0
        assert vs >= 50257  # At least GPT-2 base vocab


# ==================== Model Tests ====================

class TestModel:
    def test_forward_pass_shape(self, config):
        """Forward pass should return correct shapes."""
        from model import HybridMoECodeGenerator
        model = HybridMoECodeGenerator(config)
        
        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, config.VOCAB_SIZE, (batch_size, seq_len))
        
        logits, aux_loss = model(input_ids)
        
        assert logits.shape == (batch_size, seq_len, config.VOCAB_SIZE)
        assert isinstance(aux_loss, (float, torch.Tensor))

    def test_forward_with_padding_mask(self, config):
        """Forward pass with padding mask should work."""
        from model import HybridMoECodeGenerator
        model = HybridMoECodeGenerator(config)
        
        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, config.VOCAB_SIZE, (batch_size, seq_len))
        mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        mask[:, -4:] = 0  # Last 4 tokens are padding
        
        logits, aux_loss = model(input_ids, src_key_padding_mask=mask)
        assert logits.shape == (batch_size, seq_len, config.VOCAB_SIZE)

    def test_generate_greedy(self, config):
        """Greedy generation should produce correct output length."""
        from model import HybridMoECodeGenerator
        model = HybridMoECodeGenerator(config)
        
        input_ids = torch.randint(0, config.VOCAB_SIZE, (1, 5))
        max_new = 10
        output = model.generate(input_ids, max_new_tokens=max_new, strategy="greedy")
        
        assert output.shape[0] == 1
        assert output.shape[1] <= 5 + max_new  # Could stop early with EOS

    def test_generate_sample(self, config):
        """Sampling generation should work."""
        from model import HybridMoECodeGenerator
        model = HybridMoECodeGenerator(config)
        
        input_ids = torch.randint(0, config.VOCAB_SIZE, (1, 5))
        output = model.generate(input_ids, max_new_tokens=5, strategy="sample", top_k=10)
        assert output.shape[0] == 1

    def test_generate_beam_search(self, config):
        """Beam search should work."""
        from model import HybridMoECodeGenerator
        model = HybridMoECodeGenerator(config)
        
        input_ids = torch.randint(0, config.VOCAB_SIZE, (1, 5))
        output = model.generate(input_ids, max_new_tokens=5, strategy="beam_search", num_beams=2)
        assert output.shape[0] == 1

    def test_parameter_count(self, config):
        """Model should have reasonable parameter count."""
        from model import HybridMoECodeGenerator
        model = HybridMoECodeGenerator(config)
        total = sum(p.numel() for p in model.parameters())
        assert total > 0


# ==================== Component Tests ====================

class TestComponents:
    def test_rope(self):
        """Rotary embeddings should produce correct shape."""
        from model import RotaryPositionalEmbedding
        rope = RotaryPositionalEmbedding(dim=16, max_seq_len=64)
        x = torch.randn(2, 32, 16)
        emb = rope(x, seq_len=32)
        assert emb.shape == (32, 16)

    def test_causal_conv(self):
        """Causal conv should not change sequence length."""
        from model import CausalConv1d
        conv = CausalConv1d(channels=32, kernel_size=3)
        x = torch.randn(2, 16, 32)  # (batch, seq, channels)
        out = conv(x)
        assert out.shape == x.shape

    def test_sparse_moe(self):
        """MoE should return output + aux loss."""
        from model import SparseMoE
        moe = SparseMoE(d_model=32, d_ff=64, num_experts=4, top_k=2)
        x = torch.randn(2, 8, 32)
        out, aux_loss = moe(x)
        assert out.shape == x.shape
        assert isinstance(aux_loss, torch.Tensor)


# ==================== Evaluation Tests ====================

class TestEvaluation:
    def test_bleu_perfect(self):
        """Perfect match should give high BLEU."""
        from evaluate import compute_bleu
        text = "def add a b return a + b"
        score = compute_bleu(text, text)
        assert score > 0.99

    def test_bleu_no_match(self):
        """Completely different text should give low BLEU."""
        from evaluate import compute_bleu
        score = compute_bleu("hello world foo bar", "xyz abc def ghi")
        assert score < 0.1

    def test_exact_match(self):
        """Exact match metric should work."""
        from evaluate import compute_exact_match
        assert compute_exact_match("hello", "hello") == 1.0
        assert compute_exact_match("hello", "world") == 0.0

    def test_cer(self):
        """CER should be 0 for identical strings."""
        from evaluate import compute_character_error_rate
        assert compute_character_error_rate("hello", "hello") == 0.0
        assert compute_character_error_rate("hello", "hxllo") > 0.0

    def test_code_similarity(self):
        """Token F1 should be 1.0 for identical code."""
        from evaluate import compute_code_similarity
        code = "def foo(): return 42"
        assert compute_code_similarity(code, code) == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
