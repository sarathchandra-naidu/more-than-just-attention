from torch import nn
import torch
from typing import Optional


class Dropout(nn.Module):
    def __init__(self, p: Optional[float] = 0.5):
        self.p = p
    
    def forward(self, x: torch.Tensor):
        pass
 

class EncoderBlock(nn.Moule):
    def __init__(self, window_size: int, d_model, num_heads: int):
        super().__init__()
        self.window_size = window_size
        self.d_model = d_model
        self.num_heads
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        pass
    
    
class Encoder(nn.Module):
    def __init__(self, window_size: int, d_model, num_heads: int, num_layer: int):
        super().__init__()
        self.window_size = window_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layer = num_layer
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        pass
    

class LongFormer(nn.Module):
    def __init__(self, window_size: int, d_model, num_heads: int, num_layer: int):
        super().__init__()
        self.window_size = window_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layer = num_layer
        
    def forward(self, src_sequence: torch.Tensor):
        pass