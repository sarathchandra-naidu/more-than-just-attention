import torch
from torch import nn
from .Positional_Encodings.base import PositionalEncoding
from .Attention_variants.Original_self_Attention import MultiHeadSelfAttention, MultiHeadCrossAttention
from typing import Optional, Literal
import math
import copy
from . import utils


class FFN_Layer(nn.Module):
    """The class implements the feed forward layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, d_model: int = 512, d_ff: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.W_1 = utils.Linear(d_model, d_ff, "xavier_uniform", bias=True)
        self.W_2 = utils.Linear(d_ff, d_model, "xavier_uniform", bias=True)
        
        
    def forward(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        
        layer1_out_linear = self.W_1(x)
        layer1_out = torch.clamp(layer1_out_linear, min=0) #relu
        layer2_out = self.W_2(layer1_out)
        return layer2_out
             

class TransformerEncoderLayer(nn.Module):
    """The class impelements a single Encoder Layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_heads:int = 6, d_model:int = 512, d_ff: int = 2048, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_prob = dropout_prob
        self.layer_norm_eps = layer_norm_eps
        
        #attention_sublayer
        self.multiheaded_attention = MultiHeadSelfAttention(d_model, num_heads, attention_type="bidirectional", dropout_prob=dropout_prob)
        self.attn_layernorm = utils.LayerNormalization(d_model, layer_norm_eps, bias=True)
        self.attn_dropout = utils.Dropout(dropout_prob)
        
        #ffn sublayer
        self.ffn = FFN_Layer(d_model, d_ff)
        self.ffn_layernorm = utils.LayerNormalization(d_model, layer_norm_eps)
        self.ffn_dropout = utils.Dropout(dropout_prob)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        batch, seq_len, _  = x.shape
        
        attn_out = self.multiheaded_attention(x, mask)
        attn_dropout_out = self.attn_dropout(attn_out)
        attn_residual_out = x + attn_dropout_out
        attn_sublayer_out = self.attn_layernorm(attn_residual_out)
        
        ffn_out = self.ffn(attn_sublayer_out)
        ffn_dropout_out = self.ffn_dropout(ffn_out)
        ffn_residual_out = attn_sublayer_out + ffn_dropout_out
        ffn_sublayer_out = self.ffn_layernorm(ffn_residual_out)
        
        return ffn_sublayer_out
               
        
class Encoder(nn.Module):
    """The class Implements full multi-layered Encoder Block used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_encoder_layer: int, num_heads:int = 4, d_model:int = 512, d_ff: int = 2048, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.num_encoder_layer = num_encoder_layer
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.positional_encoder = PositionalEncoding(encoding_type="sinusoidal")
        self.dropout = utils.Dropout(dropout_prob)
        encoder_block = TransformerEncoderLayer(num_heads, d_model, d_ff, dropout_prob, layer_norm_eps)
        self.layers = nn.ModuleList([encoder_block] + [
            copy.deepcopy(encoder_block) for _ in range(self.num_encoder_layer-1)
        ])
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        batch_size, seq_len, _ = x.shape
        
        positional_encodings = self.positional_encoder(seq_len, self.d_model)
        position_embedded_tokens = positional_encodings + x
        position_embedded_dropout_out = self.dropout(position_embedded_tokens)
        layer_out = position_embedded_dropout_out
        for layer_module in self.layers:
            layer_out = layer_module(layer_out, mask)
            
        encoder_out = layer_out
        return encoder_out
   
    
class TransformerDecoderLayer(nn.Module):
    """The class impelements a single Decoder Layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_heads: int=6, d_model: int=512, d_ff: int=2048, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.num_heads = num_heads
        self.layer_norm_eps = layer_norm_eps
        self.dropout_prob = dropout_prob
        
        #causal attention sublayer
        self.causal_attn = MultiHeadSelfAttention(d_model, num_heads, attention_type="causal", dropout_prob=dropout_prob)
        self.causal_layernorm = utils.LayerNormalization(d_model, layer_norm_eps, bias=True)
        self.causal_dropout = utils.Dropout(dropout_prob)
        
        #cross attention sublayer
        self.cross_attn = MultiHeadCrossAttention(d_model, num_heads, dropout_prob=dropout_prob)
        self.cross_attn_layernorm= utils.LayerNormalization(d_model, layer_norm_eps, bias=True)
        self.cross_attn_dropout = utils.Dropout(dropout_prob)
        
        #FFn sublayer
        self.ffn = FFN_Layer(d_model, d_ff)
        self.ffn_layernorm = utils.LayerNormalization(d_model, layer_norm_eps, bias=True)
        self.ffn_dropout = utils.Dropout(dropout_prob)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None):
         
        causal_attn_out = self.causal_attn(decoder_seq, tgt_mask)
        causal_dropout_out = self.causal_dropout(causal_attn_out)
        causal_attn_residual_out = decoder_seq + causal_dropout_out
        causal_attn_sublayer_out = self.causal_layernorm(causal_attn_residual_out)
        
        cross_attn_out = self.cross_attn(encoder_seq, causal_attn_sublayer_out, src_mask)
        cross_attn_dropout_out = self.cross_attn_dropout(cross_attn_out)
        cross_attn_residual_out = causal_attn_sublayer_out + cross_attn_dropout_out
        cross_attn_sublayer_out = self.cross_attn_layernorm(cross_attn_residual_out)
        
        ffn_out = self.ffn(cross_attn_sublayer_out)
        ffn_dropout_out = self.ffn_dropout(ffn_out)
        ffn_residual_out = cross_attn_sublayer_out + ffn_dropout_out
        ffn_sublayer_out = self.ffn_layernorm(ffn_residual_out) 
        
        return ffn_sublayer_out
     
        
class Decoder(nn.Module):
    """The class Implements full multi-layered Encoder Block used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_decoder_layer: int, num_heads:int = 4, d_model:int = 512, d_ff: int = 2048, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        super().__init__()
        self.num_decoder_layer = num_decoder_layer
        self.head_dim = d_model // num_heads
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.d_model = d_model
        self.layer_norm_eps = layer_norm_eps
        self.dropout_prob = dropout_prob
        
        self.positional_encoder = PositionalEncoding(encoding_type="sinusoidal")
        self.dropout = utils.Dropout(dropout_prob)
        decoder_block =TransformerDecoderLayer(num_heads, d_model, d_ff, dropout_prob, layer_norm_eps)
        self.layers = nn.ModuleList([decoder_block] + [
            copy.deepcopy(decoder_block) for _ in range(num_decoder_layer-1)
        ])
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None):
        enc_batch_size, enc_seq_len, _ = encoder_seq.shape
        dec_batch_size, dec_seq_len, _ = decoder_seq.shape
        assert dec_batch_size == enc_batch_size, "The batch_size of both encoder and decoder must be same"
        
        positional_encodings = self.positional_encoder(dec_seq_len, self.d_model)
        position_embedded_tokens = positional_encodings + decoder_seq
        position_embedded_dropout_out = self.dropout(position_embedded_tokens)
        layer_out = position_embedded_dropout_out
        for layer_module in self.layers:
            layer_out = layer_module(encoder_seq, layer_out, src_mask, tgt_mask)
        
        decoder_out = layer_out
        return decoder_out
        
        
class Transformer(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, d_model: int, d_ff: int, pad_idx: int = 0, dropout_prob: Optional[float]= 0.1, layer_norm_eps: Optional[float]=1e-5):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.d_ff = d_ff
        self.pad_idx = pad_idx
        self.layer_norm_eps = layer_norm_eps
        self.dropout_prob = dropout_prob
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        self.encoder = Encoder(num_layers, num_heads, d_model, d_ff, dropout_prob, layer_norm_eps)
        self.decoder = Decoder(num_layers, num_heads, d_model, d_ff, dropout_prob, layer_norm_eps)
        
        self.W_o = utils.Linear(d_model, vocab_size, "xavier_uniform", bias=True)
        
        
    def make_pad_mask(self, seq: torch.Tensor):
        """
        Creates mask of shape (batch_size, seq_len)
        1 (True) means valid token, 0 (False) means padding token
        """
        mask = (seq != self.pad_idx)
        return mask
    
    def forward(self, input_seq, target_seq):
        src_mask = self.make_pad_mask(input_seq)
        tgt_mask = self.make_pad_mask(target_seq)

        src_emb = self.embedding(input_seq) * math.sqrt(self.d_model)
        tgt_emb = self.embedding(target_seq) * math.sqrt(self.d_model)        
        
        encoder_out = self.encoder(src_emb, mask=src_mask)
        decoder_out = self.decoder(
            encoder_seq=encoder_out, 
            decoder_seq=tgt_emb, 
            src_mask=src_mask, 
            tgt_mask=tgt_mask
        )
        
        logits = self.W_o(decoder_out)
        return logits