from torch import nn
import torch
from typing import Literal, Optional
import math

class LongFormerAttention(nn.Module):
    def __init__(self, input_dim: int, d_model: int, num_heads: int):
        super().__init__()
        self.input_dim = input_dim
        self.head_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        
    def forward(self):
        pass
    