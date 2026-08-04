from torch import nn
import torch.nn.functional as F
import torch
from typing import Literal, Optional
import math

class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, window_size: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        assert window_size % 2 == 0, "window_size should be an even number for symmetric context"
        
        self.head_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.window_size = window_size
        self.pad_size = window_size // 2
        
        self.W_q = nn.Parameter(torch.empty((d_model, d_model)))
        self.B_q = nn.Parameter(torch.zeros(d_model,))
        self.W_k = nn.Parameter(torch.empty((d_model, d_model)))
        self.B_k = nn.Parameter(torch.zeros(d_model,))
        self.W_v = nn.Parameter(torch.empty((d_model, d_model)))
        self.B_v = nn.Parameter(torch.zeros(d_model,))
        self.W_o = nn.Parameter(torch.empty((d_model, d_model)))
        self.B_o = nn.Parameter(torch.zeros(d_model,))
        
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        batch_size, seq_len, _ = x.shape
        
        q = ((x @ self.W_q)+self.B_q).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3)
        k = ((x @ self.W_k)+self.B_k).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3)
        v = ((x @ self.W_v)+self.B_v).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3)
        
        k_pad = F.pad(k, (0, 0, self.pad_size, self.pad_size)) #Output shape: (batch_size, num_heads, seq_len+2*pad_size, head_dim)
        v_pad = F.pad(v, (0, 0, self.pad_size, self.pad_size)) #Output shape: (batch_size, num_heads, seq_len+2*pad_size, head_dim)
        
        k_unfold = k_pad.unfold(dimension=2, size=self.window_size+1, step=1) #Output shape: (batch_size, num_heads, seq_len, head_dim,  window_size+1)
        v_unfold = v_pad.unfold(dimension=2, size=self.window_size+1, step=1).transpose(3,4) #Output shape: (batch_size, num_heads, seq_len, window_size+1, head_dim)
        
        q_uns = q.unsqueeze(3) #Output  Shape: (batch_size, num_heads, seq_len, 1, head_dim)
        
        attn_scores = q_uns @ k_unfold #Output Shape: (batch_size, num_heads, seq_len, 1, window_size+1)
        attn_scaled_scores = attn_scores / math.sqrt(self.head_dim)
        
        complete_mask = None
        if mask is None:
            complete_mask = torch.ones((batch_size, seq_len), device=x.device)
        else:
            assert mask.shape == (batch_size, seq_len), "The mask must be 2 dimensional with shape: (batch_size, seq_len)"
            complete_mask = mask
            
        complete_mask = F.pad(complete_mask, (self.pad_size, self.pad_size)) #Output Shape: (batch_size, seq_len+2*pad_size)
        complete_mask_unfolded = complete_mask.unfold(dimension=1, size=self.window_size+1, step=1) #Output Shape: (batch_size, seq_len, window_size+1)
        complete_mask_unfolded = complete_mask_unfolded.unsqueeze(1).unsqueeze(3) #Output Shape: (batch_size, 1, seq_len, 1, window_size+1)
         
        attn_masked_scores = attn_scaled_scores.masked_fill(complete_mask_unfolded==0, float('-inf'))    
        attn_normalized_scores = torch.softmax(attn_masked_scores, dim=-1)
        
        attn_output = torch.matmul(attn_normalized_scores, v_unfold).squeeze(3) #Output Shape: (batch_size, num_heads, seq_len, head_dim)
        attn_concat = attn_output.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_len, self.d_model) #Output Shape: (batch_size, seq_len, head_dim)
        
        attn_output = (attn_concat @ self.W_o) + self.B_o
              
        return attn_output
        