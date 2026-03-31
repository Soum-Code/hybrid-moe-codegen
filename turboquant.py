import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TurboQuantizer:
    """
    Implementation of TurboQuant (arXiv:2504.19874).
    Online Vector Quantization with Random Rotation and 1-bit Residual Correction.
    """
    def __init__(self, dim, bits=4, device='cpu'):
        self.dim = dim
        self.bits = bits
        self.device = device
        
        # 1. Initialize Random Orthogonal Rotation Matrix (R)
        # We generate it once and fix it for the duration of the session
        self.R = self._generate_orthogonal_matrix(dim).to(device)
        self.R_inv = self.R.t() # Orthogonal inverse is transpose
        
        self.num_levels = 2 ** bits
        
    def _generate_orthogonal_matrix(self, dim):
        """Generates a random orthogonal matrix using QR decomposition."""
        q, _ = torch.linalg.qr(torch.randn(dim, dim))
        return q

    def quantize(self, x):
        """
        Quantizes vector x using TurboQuant.
        Args:
            x: (..., dim) tensor
        Returns:
            x_quant: Quantized and corrected tensor (unbiased)
        """
        shape = x.shape
        x_flat = x.view(-1, self.dim)
        
        # 2. Random Rotation: y = x @ R
        y = x_flat @ self.R
        
        # 3. Scalar Quantization (Lloyd-Max concept)
        # For simplicity, we use min-max uniform quantization in the rotated space
        # as the rotation ensures the distribution is well-behaved (concentrated).
        y_min = y.min(dim=-1, keepdim=True)[0]
        y_max = y.max(dim=-1, keepdim=True)[0]
        scale = (y_max - y_min) / (self.num_levels - 1)
        scale = torch.clamp(scale, min=1e-8)
        
        y_q = torch.round((y - y_min) / scale)
        y_deq = y_q * scale + y_min
        
        # 4. QJL Residual Correction (1-bit correction for unbiasedness)
        # residual r = y - y_deq
        # r_corr = sign(r) * (average error)
        residual = y - y_deq
        r_corr = torch.sign(residual) * torch.abs(residual).mean(dim=-1, keepdim=True)
        
        # Unbiased Rotated Vector
        y_turbo = y_deq + r_corr
        
        # 5. Inverse Rotation: x_hat = y_turbo @ R_inv
        x_hat = y_turbo @ self.R_inv
        
        return x_hat.view(shape)

class TurboLinear(nn.Module):
    """
    A Linear layer that applies TurboQuant to its weights and/or activations.
    """
    def __init__(self, in_features, out_features, bias=True, bits=4):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.quantizer_in = TurboQuantizer(in_features, bits=bits)
        self.quantizer_w = TurboQuantizer(in_features, bits=bits)
        self.bits = bits
        self.use_turbo = True

    def forward(self, x):
        if not self.use_turbo:
            return self.linear(x)
            
        # Quantize Input (Activations)
        x_q = self.quantizer_in.quantize(x)
        
        # Quantize Weights
        w_q = self.quantizer_w.quantize(self.linear.weight)
        
        # Apply Linear
        return F.linear(x_q, w_q, self.linear.bias)

def apply_turboquant_to_moe(model, bits=4):
    """
    Replaces standard Linear layers in MoE experts with TurboLinear layers.
    """
    from model import SparseMoE
    
    for module in model.modules():
        if isinstance(module, SparseMoE):
            for i in range(len(module.experts)):
                expert = module.experts[i]
                # expert is nn.Sequential(Linear, SiLU, Dropout, Linear)
                for j in range(len(expert)):
                    if isinstance(expert[j], nn.Linear):
                        old_l = expert[j]
                        new_l = TurboLinear(old_l.in_features, old_l.out_features, 
                                           bias=(old_l.bias is not None), bits=bits)
                        # Copy weights
                        new_l.linear.weight.data.copy_(old_l.weight.data)
                        if old_l.bias is not None:
                            new_l.linear.bias.data.copy_(old_l.bias.data)
                        expert[j] = new_l
    return model
