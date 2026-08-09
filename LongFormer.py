from torch import nn
import torch
from typing import Optional, Literal
import copy
import math
from . import utils
from .Attention_variants.LongFormerAttention import LongFormerAttention 


class LongFormer_FFN(nn.Module):
    """The class implements the feed forward layer as used in LongFormer Paper"""
    def __init__(self, d_model: int = 768, d_ff: int = 3072):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.W_1 = utils.Linear(d_model, d_ff, "xavier_uniform", bias=True)
        self.non_linear_fn = nn.GELU()
        self.W_2 = utils.Linear(d_ff, d_model, "xavier_uniform", bias=True)
        
        
    def forward(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        
        layer1_out_linear = self.W_1(x)
        layer1_out = self.non_linear_fn(layer1_out_linear)
        layer2_out = self.W_2(layer1_out)
        return layer2_out
    

class LongformerEncoderBlock(nn.Module):
    def __init__(self, window_size: int, d_model: int, d_ff: int, num_heads: int, dilation: int, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        super().__init__()
        self.window_size = window_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.dilation = dilation
        self.dropout_prob = dropout_prob
        self.layer_norm_eps = layer_norm_eps
        #attention sublayer
        self.longformer_attn = LongFormerAttention(d_model, num_heads, window_size, dilation, dropout_prob=dropout_prob)
        self.attn_layernorm = utils.LayerNormalization(d_model, layer_norm_eps, bias=True)  #LongFormer paper used bias in LayerNorm
        self.attn_dropout = utils.Dropout(dropout_prob)
        
        #ffn sublayer
        self.ffn = LongFormer_FFN(d_model, d_ff)
        self.ffn_layernorm = utils.LayerNormalization(d_model, layer_norm_eps, bias=True)
        self.ffn_dropout = utils.Dropout(dropout_prob)
        
    def forward(self, x: torch.Tensor, global_indices: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None):
        
        attn_out = self.longformer_attn(x, global_indices, mask)
        attn_dropout_out = self.attn_dropout(attn_out)
        attn_residual_out = attn_dropout_out + x
        attn_sublayer_out = self.attn_layernorm(attn_residual_out)
        
        ffn_out = self.ffn(attn_sublayer_out)
        ffn_dropout_out = self.ffn_dropout(ffn_out)
        ffn_residual_out = attn_sublayer_out + ffn_dropout_out
        ffn_sublayer_out = self.ffn_layernorm(ffn_residual_out)
        
        return ffn_sublayer_out
    
    
    
class Encoder(nn.Module):
    def __init__(self, num_layer: int, max_seq_len: int, window_size: int, d_model: int, d_ff: int, num_heads: int, dilation: int, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        super().__init__()
        self.num_layer = num_layer
        self.max_seq_len = max_seq_len
        self.window_size = window_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.dilation = dilation
        self.dropout_prob = dropout_prob
        self.layer_norm_eps = layer_norm_eps
        self.positional_encoding = nn.Embedding(max_seq_len, d_model) #learned positional encodings
        encoder_block = LongformerEncoderBlock(window_size, d_model, d_ff, num_heads, dilation, dropout_prob, layer_norm_eps)
        self.layers = nn.ModuleList([encoder_block] + [
            copy.deepcopy(encoder_block) for _ in range(num_layer-1)
        ])
        
        self.dropout = utils.Dropout(dropout_prob)
        
    def forward(self, x: torch.Tensor, global_indices: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None):
        
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        positional_encodings = self.positional_encoding(torch.arange(seq_len, device=device).unsqueeze(0)) #Output shape: (seq_len, d_model)
        position_embedded_tokens = positional_encodings + x
        position_embedded_dropout = self.dropout(position_embedded_tokens)
        res = position_embedded_dropout
        for layer_module in self.layers:
            res = layer_module(res, global_indices, mask)
        
        return res
    

class LongFormer(nn.Module):
    def __init__(self, vocab_size: int, pad_idx: int, num_layer: int, max_seq_len: int, window_size: int, d_model: int, d_ff: int, num_heads: int, dilation: int, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.num_layer = num_layer
        self.max_seq_len = max_seq_len
        self.window_size = window_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_heads = num_heads
        self.dilation = dilation
        self.dropout_prob = dropout_prob
        self.layer_norm_eps = layer_norm_eps
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = Encoder(num_layer, max_seq_len, window_size, d_model, d_ff, num_heads, dilation, dropout_prob, layer_norm_eps)        
    
    def make_pad_mask(self, seq_indices: torch.Tensor):
        """
        Args:
            seq_indices: sequence indices shape: (batch_size, seq_len)
        Returns:
            returns a tensor with shape: (batch_size, seq_len)
        """
        mask = (seq_indices != self.pad_idx)
        return mask
        
    
    def forward(self, src_seq: torch.Tensor, global_indices: torch.Tensor):
        
        assert src_seq.dim() == 2, "sequence must be 2-dimensional"
        
        src_mask = self.make_pad_mask(src_seq)
        src_emb = self.embedding(src_seq) * math.sqrt(self.d_model)
        encoder_out = self.encoder(src_emb, global_indices, src_mask)
        
        return encoder_out