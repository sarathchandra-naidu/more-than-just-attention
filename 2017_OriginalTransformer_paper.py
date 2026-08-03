import torch
from torch import nn
from .Positional_Encodings.base import PositionalEncoding
from .Attention_variants.Original_self_Attention import MultiHeadSelfAttention, MultiHeadCrossAttention
from typing import Optional, Literal


class FFN_Layer(nn.Module):
    """The class implements the feed forward layer as used in 2017 transformer paper by Vasvani et.al"""
    def __init__(self, d_model: int = 512, d_ff: int = 2048):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.W_1 = nn.parameter(torch.empty((d_model, d_ff)))
        self.b_1 = nn.parameter(torch.empty((d_ff,)))
        self.W_2 = nn.parameter(torch.empty((d_ff, d_model)))
        self.b_2 = nn.parameter(torch.empty((d_model,)))
        
        nn.init.xavier_uniform_(self.W_1)
        nn.init.xavier_uniform_(self.b_1)
        nn.init.xavier_uniform_(self.W_2)
        nn.init.xavier_uniform_(self.b_2)        
        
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
        
        nn.init.xavier_uniform_(self.gamma)
        nn.init.xavier_uniform_(self.beta)
        
    def forward(self, x: torch.Tensor):
        batch, seq_len, _ = x.shape
        var_, mean_ = torch.Var_mean(x, dim=-1)
        res = (x-mean_.unsqueeze(-1))/var_.unsqueeze(-1)
        res = self.gamma * res + self.beta
        return res


class TransformerEncoderLayer(nn.Module):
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
    """The class Implements encoder part used in original Transformer Layer by vaswani et.al"""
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
    
    def forward(self, x: torch.Tensor):
        batch_size, seq_len, _ = x.shape
        
        positional_encodings = self.positional_encoder(seq_len, self.head_dim)
        position_embedded_tokens = positional_encodings + x
        layer_out = position_embedded_tokens
        for _ in range(self.num_ecoder_layer):
            layer_out = self.encoder_layer(layer_out)
            
        encoder_out = layer_out
        return encoder_out
   
    
class TransformerDecoderLayer(nn.Module):
    """The class Implements decoder part used in original Transformer Layer by vaswani et.al"""
    def __init__(self, vocab_size: int, num_heads: int=6, d_model: int=512, d_ff: int=2048):
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        self.causal_attention = MultiHeadSelfAttention(d_model, num_heads, attention_type="causal")
        self.cross_attention = MultiHeadCrossAttention(d_model, num_heads)
        self.layer_normalization = LayerNormalization(d_model)
        self.ffn = FFN_Layer(d_model, d_ff)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, encoder_mask: Optional[torch.Tensor] = None, decoder_mask: Optional[torch.Tensor] = None):
         
        causal_attn = self.causal_attention(decoder_seq, decoder_mask)
        causal_attn_normalized = self.layer_normalization(causal_attn)
        causal_attn_sublayer_out = decoder_seq + causal_attn_normalized
        
        encoder_decoder_mask = None  # Combine encoder and decoder mask
        cross_attn = self.cross_attention(encoder_seq, causal_attn_sublayer_out, encoder_decoder_mask)
        cross_attn_normalized = self.layer_normalization(cross_attn)
        cross_attn_sublayer_out = causal_attn_sublayer_out + cross_attn_normalized
        
        ffn_out = self.ffn(cross_attn_sublayer_out)
        ffn_normalized = self.layer_normalization(ffn_out)
        ffn_sublayer_out = ffn_normalized + cross_attn_sublayer_out
        
        return ffn_sublayer_out
     
        
class Decoder(nn.Module):
    def __init__(self, vocab_size, num_decoder_layer: int, num_heads:int = 4, d_model:int = 512, d_ff: int = 2048):
        self.vocab_size = vocab_size
        self.num_decoder_layer = num_decoder_layer
        self.head_dim = d_model // num_heads
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.positional_encoder = PositionalEncoding(encoding_type="sinusoidal")
        self.decoder_layer =TransformerDecoderLayer(vocab_size, num_heads, d_model, d_ff)
        
    def forward(self, encoder_seq: torch.Tensor, decoder_seq: torch.Tensor, encoder_mask: Optional[torch.Tensor] = None, decoder_mask: Optional[torch.Tensor] = None):
        batch_size, enc_seq_len, _ = encoder_seq
        
        dec_seq_len = decoder_seq.shape[1] 
        positional_encodings = self.positional_encoder(dec_seq_len, self.head_dim)
        position_embedded_tokens = positional_encodings + decoder_seq
        layer_out = position_embedded_tokens
        for _ in range(self.num_decoder_layer):
            layer_out = self.decoder_layer(encoder_seq, layer_out, encoder_mask, decoder_mask)
        
        decoder_out = layer_out
        return decoder_out
        
        
class Original2017Transformer(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, d_model: int, d_ff):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.d_ff = d_ff
        self.encoder = Encoder(num_layers, num_heads, d_model, d_ff)
        self.decoder = Decoder(vocab_size, num_layers, num_heads, d_model, d_ff)
        
    def forward(self, input_seq, target_seq, mode=Literal["train", "target"]):
        pass
    
        
        
        