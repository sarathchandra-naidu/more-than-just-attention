import torch
from torch import nn
from .Positional_Encodings.base import PositionalEncoding
from .Attention_variants.Original_self_Attention import MultiHeadSelfAttention, MultiHeadCrossAttention
from typing import Optional, Literal
import math

class FFN_Layer(nn.Module):
    """The class implements the feed forward layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, d_model: int = 512, d_ff: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.W_1 = nn.Parameter(torch.empty((d_model, d_ff)))
        self.b_1 = nn.Parameter(torch.empty((d_ff,)))
        self.W_2 = nn.Parameter(torch.empty((d_ff, d_model)))
        self.b_2 = nn.Parameter(torch.empty((d_model,)))
        
        nn.init.xavier_uniform_(self.W_1)
        nn.init.zeros_(self.b_1)
        nn.init.xavier_uniform_(self.W_2)
        nn.init.zeros_(self.b_2)        
        
    def forward(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        
        layer1_out_linear = x @ self.W_1 + self.b_1
        layer1_out = torch.max(0, layer1_out_linear)
        layer2_out = layer1_out @ self.W_2 + self.b_2
        return layer2_out
             
    
class LayerNormalization(nn.Module):
    """The class impelements Layer Normalization as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, d_model:int, eps:Optional[float]=1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps=eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        
        
    def forward(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        var_, mean_ = torch.var_mean(x, dim=-1, keepdim=True)
        res = (x - mean_)/torch.sqrt(var_ + self.eps)
        res = self.gamma * res + self.beta
        return res


class TransformerEncoderLayer(nn.Module):
    """The class impelements a single Encoder Layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_heads:int = 6, d_model:int = 512, d_ff: int = 2048):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.multiheaded_attention = MultiHeadSelfAttention(d_model, num_heads, attention_type="bidirectional")
        self.layer_normalization = LayerNormalization(d_model)
        self.ffn = FFN_Layer(d_model, d_ff)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        batch, seq_len, _  = x.shape
        
        attn_out = self.multiheaded_attention(x, mask)
        attn_normalized_out = self.layer_normalization(attn_out)
        attn_sublayer_out = x + attn_normalized_out
        
        ffn_out = self.ffn(attn_sublayer_out)
        ffn_normalized_out = self.layer_normalization(ffn_out)
        ffn_sublayer_out = attn_sublayer_out + ffn_normalized_out
        return ffn_sublayer_out
               
        
class Encoder(nn.Module):
    """The class Implements full multi-layered Encoder Block used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_encoder_layer: int, num_heads:int = 4, d_model:int = 512, d_ff: int = 2048):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.num_ecoder_layer = num_encoder_layer
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.positional_encoder = PositionalEncoding(encoding_type="sinusoidal")
        self.encoder_layer = TransformerEncoderLayer(num_heads, d_model, d_ff)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        batch_size, seq_len, _ = x.shape
        
        positional_encodings = self.positional_encoder(seq_len, self.head_dim)
        position_embedded_tokens = positional_encodings + x
        layer_out = position_embedded_tokens
        for _ in range(self.num_ecoder_layer):
            layer_out = self.encoder_layer(layer_out, mask)
            
        encoder_out = layer_out
        return encoder_out
   
    
class TransformerDecoderLayer(nn.Module):
    """The class impelements a single Decoder Layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_heads: int=6, d_model: int=512, d_ff: int=2048):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.num_heads = num_heads
        self.causal_attention = MultiHeadSelfAttention(d_model, num_heads, attention_type="causal")
        self.cross_attention = MultiHeadCrossAttention(d_model, num_heads)
        self.layer_normalization = LayerNormalization(d_model)
        self.ffn = FFN_Layer(d_model, d_ff)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None):
         
        causal_attn = self.causal_attention(decoder_seq, tgt_mask)
        causal_attn_normalized = self.layer_normalization(causal_attn)
        causal_attn_sublayer_out = decoder_seq + causal_attn_normalized
        
        cross_attn = self.cross_attention(encoder_seq, causal_attn_sublayer_out, src_mask, tgt_mask)
        cross_attn_normalized = self.layer_normalization(cross_attn)
        cross_attn_sublayer_out = causal_attn_sublayer_out + cross_attn_normalized
        
        ffn_out = self.ffn(cross_attn_sublayer_out)
        ffn_normalized = self.layer_normalization(ffn_out)
        ffn_sublayer_out = ffn_normalized + cross_attn_sublayer_out
        
        return ffn_sublayer_out
     
        
class Decoder(nn.Module):
    """The class Implements full multi-layered Encoder Block used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, num_decoder_layer: int, num_heads:int = 4, d_model:int = 512, d_ff: int = 2048):
        super().__init__()
        self.num_decoder_layer = num_decoder_layer
        self.head_dim = d_model // num_heads
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.positional_encoder = PositionalEncoding(encoding_type="sinusoidal")
        self.decoder_layer =TransformerDecoderLayer(num_heads, d_model, d_ff)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, src_mask: Optional[torch.Tensor] = None, tgt_mask: Optional[torch.Tensor] = None):
        enc_batch_size, enc_seq_len, _ = encoder_seq.shape
        dec_batch_size, dec_seq_len, _ = decoder_seq.shape
        assert dec_batch_size == enc_batch_size, "The batch_size of both encoder and decoder must be same"
        
        positional_encodings = self.positional_encoder(dec_seq_len, self.head_dim)
        position_embedded_tokens = positional_encodings + decoder_seq
        layer_out = position_embedded_tokens
        for _ in range(self.num_decoder_layer):
            layer_out = self.decoder_layer(encoder_seq, layer_out, src_mask, tgt_mask)
        
        decoder_out = layer_out
        return decoder_out
        
        
class Transformer(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, d_model: int, d_ff: int, pad_idx: int = 0):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.d_ff = d_ff
        self.pad_idx = pad_idx
        
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        self.encoder = Encoder(num_layers, num_heads, d_model, d_ff)
        self.decoder = Decoder(vocab_size, num_layers, num_heads, d_model, d_ff)
        
        self.W_o = nn.Parameter(torch.empty((d_model, vocab_size)))
        self.b_o = nn.Parameter(torch.empty((vocab_size,)))
        nn.init.xavier_uniform_(self.W_o)
        nn.init.zeros_(self.b_o)
        
    def make_pad_mask(self, seq: torch.Tensor):
        """
        Creates mask of shape (batch_size, 1, 1, seq_len)
        1 (True) means valid token, 0 (False) means padding token
        """
        mask = (seq != self.pad_idx).unsqueeze(1).unsqueeze(2)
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
        
        logits = decoder_out @ self.W_o + self.b_o 
        return logits