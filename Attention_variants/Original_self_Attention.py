from torch import nn
import torch
from typing import Literal, Optional
import math
from .. import utils


class MultiHeadSelfAttention(nn.Module):
    """
    The class implements Multiheaded self Attention as used in 2017 transformer paper by Vasvani et.al
    """
    
    def __init__(self, d_model: int,  num_heads: int, attention_type: Literal["causal", "bidirectional"] = "bidirectional", dropout_prob: Optional[float]= 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.attention_type = attention_type
        self.head_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.dropout_prob = dropout_prob
        
        self.W_q = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.W_k = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.W_v = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.W_o = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.dropout = utils.Dropout(dropout_prob)

    def forward(self, seq: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            seq (torch.Tensor): Input sequence of shape (batch_size, seq_len, input_dim).
            attention_type (str): Type of attention to apply. Options are "causal" or "bidirectional".
            mask (torch.Tensor, optional): Mask to apply to attention scores. shape: (batch_size, seq_len). 0 for invalid/padding tokens and 1 for valid tokens
        
        Returns:
            torch.Tensor: Output sequence after applying self-attention.
        """
        batch_size, seq_len, _ = seq.shape
        device = seq.device
        
        q = self.W_q(seq)
        k = self.W_k(seq)
        v = self.W_v(seq)
        
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2) #Output shape: (batch_size, num_heads, seq_len, head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) 
        attn_scaled_scores = attn_scores / math.sqrt(self.head_dim)
        
        padding_mask = None
        if mask is not None:
            assert mask.shape == (batch_size, seq_len)
            padding_mask = mask.clone().detach()
            if padding_mask.dtype != torch.int:
                padding_mask = padding_mask.to(torch.int, device=device)
        else:
            padding_mask = torch.ones((batch_size, seq_len), dtype=torch.int, device=seq.device)
        padding_mask = padding_mask.unsqueeze(1).unsqueeze(1) #Output shape: (batch_size, 1, 1, seq_len)
        attn_masked_scores = attn_scaled_scores.masked_fill(padding_mask == 0, float('-inf'))
        
        causal_mask = None
        if self.attention_type=="causal":
            causal_mask = torch.ones((seq_len, seq_len), dtype=torch.int, device=device)
            causal_mask= 1 - torch.triu(causal_mask, diagonal=1)
            attn_masked_scores = attn_masked_scores.masked_fill(causal_mask == 0, float('-inf'))
        
        attn_normalized_scores = torch.softmax(attn_masked_scores, dim=-1)
        attn_normalized_dropout_out = self.dropout(attn_normalized_scores)
        attn_output = torch.matmul(attn_normalized_dropout_out, v)
        attn_concat = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        result = self.W_o(attn_concat)
        return result
    
    
class MultiHeadCrossAttention(nn.Module):
    """The class implements MultiHeaded Cross Attention used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, d_model: int, num_heads: int, dropout_prob: Optional[float]= 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_prob = dropout_prob
        
        self.W_q = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.W_k = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.W_v = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.W_o = utils.Linear(d_model, d_model, "xavier_uniform", bias=False)
        self.dropout = utils.Dropout(dropout_prob)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, src_mask: Optional[torch.Tensor] = None):
        """
        Args:
            decoder_seq: The target sequence from the decoder (batch_size, dec_seq_len, d_model)
            encoder_seq: The source sequence from the encoder (batch_size, enc_seq_len, d_model)
            src_mask: Optional mask to prevent attention to padding in the encoder sequence, with shape (batch_size, enc_seq_len)
        Returns:
            A tensor with shape: (batch_shape, dec_seq_len , d_model)
        """
        
        assert decoder_seq.shape[0] == encoder_seq.shape[0], "The batch size must be same for both source and target"
        batch_size, dec_seq_len, _ =  decoder_seq.shape
        enc_seq_len = encoder_seq.shape[1]
        
        q = self.W_q(decoder_seq)
        k = self.W_k(encoder_seq)
        v = self.W_v(encoder_seq)
        
        q = q.view(batch_size, dec_seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # Output shape: (batch_size, num_heads, dec_seq_len, head_dim)
        k = k.view(batch_size, enc_seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # Output shape: (batch_size, num_heads, enc_seq_len, head_dim)
        v = v.view(batch_size, enc_seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # Output shape: (batch_size, num_heads, enc_seq_len, head_dim)
        
        attn_scores = torch.matmul(q, k.transpose(2, 3)) # Output shape: (batch_size, num_heads, dec_seq_len, enc_seq_len)
        attn_scaled_scores = attn_scores / math.sqrt(self.head_dim)
        attn_masked_scores = attn_scaled_scores
        
            
        if src_mask is not None:
            assert src_mask.shape == (batch_size, enc_seq_len), "The shape of source mask should be (batch_seq, encoder_seq_len) "
            padding_mask = src_mask.unsqueeze(1).unsqueeze(1) #Output shape: (batch_size, 1, 1, seq_len)
            attn_masked_scores = attn_scaled_scores.masked_fill(padding_mask == 0, float('-inf'))
        
        attn_normalized_scores = torch.softmax(attn_masked_scores, dim=-1) # Output shape: (batch_size, num_heads, dec_seq_len, enc_seq_len)
        attn_normalized_dropout_out = self.dropout(attn_normalized_scores)
        attn_output = torch.matmul(attn_normalized_dropout_out, v) # Output shape: (batch_size, num_heads, dec_seq_len, head_dim)
        attn_concat = attn_output.transpose(1, 2).contiguous().view(batch_size, dec_seq_len, self.d_model)
        
        result = self.W_o(attn_concat)  # Output shape: (batch_size, dec_seq_len, head_dim)
        return result
             
        