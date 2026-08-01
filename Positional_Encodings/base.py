import torch
from torch import nn
from . import ALIBI, ROPE, Sinusoidal
from typing import Optional

class PositionalEncoding(nn.Module):
    def __init__(self, encoding_type: str = "sinusoidal"):
        super().__init__()
        self.encoding_type = encoding_type

    def forward(self, seq_len: int, embed_dim: Optional[int] = None, num_heads: Optional[int] = None) -> torch.Tensor:
        if self.encoding_type == "sinusoidal":
            if embed_dim is None:
                raise ValueError("embed_dim is required for sinusoidal positional encoding")
        if self.encoding_type == "alibi":
            if num_heads is None:
                raise ValueError("num_heads is required for ALiBi positional encoding")
            
        if self.encoding_type == "sinusoidal":
            return Sinusoidal.sinusoidal_encoding(seq_len, embed_dim)
        elif self.encoding_type == "alibi":
            return ALIBI.alibi_encoding(seq_len, num_heads)    
        elif self.encoding_type == "rope":
            raise NotImplementedError("ROPE positional encoding is not implemented yet.")