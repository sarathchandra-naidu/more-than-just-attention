from torch import nn
import torch
from typing import Literal, Optional
import math

class MultiHeadSelfAttention(nn.Module):
    """
    The class implements Multiheaded self Attention as used in 2017 transformer paper by Vasvani et.al
    """
    
    def __init__(self, d_model: int,  num_heads: int, attention_type: Literal["causal", "bidirectional"] = "bidirectional",):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.attention_type = attention_type
        self.head_dim = d_model // num_heads
        self.d_model = d_model
        self.num_heads = num_heads
        self.W_q = nn.Parameter(torch.empty((self.d_model, self.d_model)))
        self.W_k = nn.Parameter(torch.empty((self.d_model, self.d_model)))
        self.W_v = nn.Parameter(torch.empty((self.d_model, self.d_model)))
        self.W_o = nn.Parameter(torch.empty((self.d_model, self.d_model)))
        
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)

    def forward(self, seq: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            seq (torch.Tensor): Input sequence of shape (batch_size, seq_len, input_dim).
            attention_type (str): Type of attention to apply. Options are "causal" or "bidirectional".
            mask (torch.Tensor, optional): Mask to apply to attention scores.
        
        Returns:
            torch.Tensor: Output sequence after applying self-attention.
        """
        batch_size, seq_len, _ = seq.shape
        
        complete_mask = None
        if mask is not None:
            complete_mask = mask.clone().detach()
        causal_mask = None
        if self.attention_type=="causal":
            causal_mask = torch.full((seq_len, seq_len), float('-inf'), requires_grad=False)
            causal_mask= torch.triu(causal_mask, diagonal=1)
            if complete_mask is not None:
                complete_mask = complete_mask + causal_mask
            else:
                complete_mask=causal_mask
                 
        
        q = torch.matmul(seq, self.W_q)
        k = torch.matmul(seq, self.W_k)
        v = torch.matmul(seq, self.W_v)
        
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) 
        attn_scaled_scores = attn_scores / math.sqrt(self.head_dim)
        attn_masked_scores = attn_scaled_scores
        if complete_mask is not None:
            # Assuming mask is (batch_size, 1, 1, seq_len) or broadcastable
            attn_masked_scores = attn_scaled_scores.masked_fill(complete_mask == 0, float('-inf'))
        
        attn_normalized_scores = torch.softmax(attn_masked_scores, dim=-1)
        attn_output = torch.matmul(attn_normalized_scores, v)
        attn_concat = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        result = attn_concat @ self.W_o
        return result
    
    
class MultiHeadCrossAttention(nn.Module):
    """The class implements MultiHeaded Cross Attention used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.W_q = nn.Parameter(torch.empty((d_model, d_model)))
        self.W_k = nn.Parameter(torch.empty((d_model, d_model)))
        self.W_v = nn.Parameter(torch.empty((d_model, d_model)))
        self.W_o = nn.Parameter(torch.empty((d_model, d_model)))
        
        nn.init.xavier_uniform_(self.W_q)
        nn.init.xavier_uniform_(self.W_k)
        nn.init.xavier_uniform_(self.W_v)
        nn.init.xavier_uniform_(self.W_o)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None):
        """
        Args:
            decoder_seq: The target sequence from the decoder (batch_size, dec_seq_len, d_model)
            encoder_seq: The source sequence from the encoder (batch_size, enc_seq_len, d_model)
            mask: Optional mask to prevent attention to padding in the encoder sequence, with shape (batch_size, )
        Returns:
            A tensor with shape: (batch_shape,  , d_model)
        """
        
        assert decoder_seq.shape[0] == encoder_seq.shape[0], "The batch size must be same for both source and target"
        batch_size, dec_seq_len, _ =  decoder_seq.shape
        enc_seq_len = encoder_seq.shape[1]
                
        if src_mask is not None:
            assert src_mask.shape == (batch_size, enc_seq_len), "The shape of source mask should be (batch_seq, encoder_seq_len) "
            src_mask_new = src_mask.unsqueeze(1).unsqueeze(2)
        if tgt_mask is not None:
            assert tgt_mask.shape == (batch_size, dec_seq_len), "The shape of target mask should be (batch_seq, decoder_seq_len)"
            tgt_mask_new = tgt_mask.unsqueeze(1).unsqueeze(3)
        
        q = decoder_seq @ self.W_q
        k = encoder_seq @ self.W_k
        v = encoder_seq @ self.W_v
        
        q = q.view(batch_size, dec_seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # Output shape: (batch_size, num_heads, dec_seq_len, head_dim)
        k = k.view(batch_size, enc_seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # Output shape: (batch_size, num_heads, enc_seq_len, head_dim)
        v = v.view(batch_size, enc_seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3) # Output shape: (batch_size, num_heads, enc_seq_len, head_dim)
        
        attn_scores = torch.matmul(q, k.transpose(2, 3)) # Output shape: (batch_size, num_heads, dec_seq_len, enc_seq_len)
        attn_scaled_scores = attn_scores / math.sqrt(self.head_dim)
        attn_masked_scores = attn_scaled_scores
        
            
        complete_mask = None
        if src_mask is not None:
            complete_mask = src_mask_new
            if tgt_mask is not None:
                complete_mask += tgt_mask_new
        else:
            if tgt_mask is not None:
                complete_mask = tgt_mask_new   
        if complete_mask is not None:    
            attn_masked_scores = attn_scaled_scores.masked_fill(complete_mask.unsqueeze(1) == 0, float('-inf'))
        
        attn_normalized_scores = torch.softmax(attn_masked_scores, dim=-1) # Output shape: (batch_size, num_heads, dec_seq_len, enc_seq_len)
        attn_output = torch.matmul(attn_normalized_scores, v) # Output shape: (batch_size, num_heads, dec_seq_len, head_dim)
        attn_concat = attn_output.transpose(1, 2).contiguous().view(batch_size, dec_seq_len, self.d_model)
        
        result = attn_concat @ self.W_o  # Output shape: (batch_size, dec_seq_len, head_dim)
        return result
             
        