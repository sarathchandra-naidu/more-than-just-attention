from torch import nn
import torch
from ..Positional_Encodings.base import PositionalEncoding
from typing import Literal, Optional

class OriginalSelfAttentionModule(nn.Module):
    def __init__(self, input_dim: int, d_model: int,  num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.input_dim = input_dim
        self.attn_out_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.query_projection = torch.rand((input_dim, self.attn_out_dim)).unsqueeze(0).repeat(num_heads, 1, 1)
        self.key_projection = torch.rand((input_dim, self.attn_out_dim)).unsqueeze(0).repeat(num_heads, 1, 1)
        self.value_projection = torch.rand((input_dim, self.attn_out_dim)).unsqueeze(0).repeat(num_heads, 1, 1)
        self.Output_projection = nn.Linear(self.attn_out_dim * self.num_heads, self.d_model)

    def forward(self, seq: torch.Tensor, attention_type: Literal["causal", "bidirectional"] = "bidirectional", mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            seq (torch.Tensor): Input sequence of shape (batch_size, seq_len, input_dim).
            attention_type (str): Type of attention to apply. Options are "causal" or "bidirectional".
            mask (torch.Tensor, optional): Mask to apply to attention scores.
        
        Returns:
            torch.Tensor: Output sequence after applying self-attention.
        """
        batch_size, seq_len, _ = seq.shape
        
        if attention_type == "causal":
            raise NotImplementedError("Causal attention is not implemented yet.")
        
        query = torch.matmul(seq.unsqueeze(1), self.query_projection.unsqueeze(0).repeat(batch_size, 1, 1, 1))
        key = torch.matmul(seq.unsqueeze(1), self.key_projection.unsqueeze(0).repeat(batch_size, 1, 1, 1))
        value = torch.matmul(seq.unsqueeze(1), self.value_projection.unsqueeze(0).repeat(batch_size, 1, 1, 1))
        
        attn_scores = torch.matmul(query, key)
        attn_scaled_scores = attn_scores / (self.attn_out_dim ** 0.5)
        if mask is not None:
            attn_scaled_scores = attn_scaled_scores.masked_fill(mask == 0, 0, float('-inf'))
        attn_normalized_scores = torch.softmax(attn_scaled_scores, dim=-1)
        
        attn_output = torch.matmul(attn_normalized_scores , value)
        
        attn_concat = attn_output.reshape(batch_size, seq_len, self.attn_out_dim * self.num_heads)
        result = self.Output_projection(attn_concat)
        
        return result
        
