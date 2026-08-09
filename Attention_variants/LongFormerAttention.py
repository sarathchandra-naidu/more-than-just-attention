from torch import nn
import torch.nn.functional as F
import torch
from typing import Literal, Optional
import math
from .. import utils
 
 
         
class LongFormerAttention(nn.Module):
    """
    The class implements sliding window attention with dilation and global token attention.
    """
    def __init__(self, d_model: int, num_heads: int, window_size: int, dilation: int=1, dropout_prob: Optional[float] = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"  
        assert window_size % 2 == 0, "window_size should be an even number"    # Here, window_size is the no. of tokens any non-global token will attend to excluding itself
        assert dilation>0, "Dilation must be more than 0"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_size = window_size
        self.dilation = dilation
        self.pad_size = (window_size//2)*dilation
        self.dropout_prob = dropout_prob
        
        # local attention matrices
        self.W_q_local = utils.Linear(d_model, d_model, "xavier_uniform", bias=True)
        self.W_k_local = utils.Linear(d_model, d_model, "xavier_uniform", bias=True)
        self.W_v_local = utils.Linear(d_model, d_model, "xavier_uniform", bias=True)
        # global attention matrices
        self.W_q_global = utils.Linear(d_model, d_model, "xavier_uniform", bias=True)
        self.W_k_global = utils.Linear(d_model, d_model, "xavier_uniform", bias=True)
        self.W_v_global = utils.Linear(d_model, d_model, "xavier_uniform", bias=True)
        
        self.W_o = utils.Linear(d_model, d_model, bias=True)
        
        self.dropout = utils.Dropout(dropout_prob)
        
    def forward(self, x: torch.Tensor, global_indices: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: (batch_size, seq_Len, d_model)
            padding_mask: (batch_size, seq_Len) ---> 1 for valid tokens, 0 for padding
            global_indices: (batch_size, num_global_tokens) - Indices of tokens that have global attention (e.g., [[0]] for CLS)
        Returns:
            A tensor with shape: (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape
        device=x.device
        
        #Local q, k, v
        q_local_interim = self.W_q_local(x) #Output shape: (batch_size, seq_len, d_model)
        k_local_interim = self.W_k_local(x)
        v_local_interim = self.W_v_local(x)   
        
        #Global q, k, v
        q_global_interim = self.W_q_global(x) #Output shape: (batch_size, seq_len, d_model)
        k_global_interim = self.W_k_global(x)
        v_global_interim = self.W_v_global(x)
        
        has_global = global_indices is not None and global_indices.size(1) > 0
        
        #mask_local: it tells whether the token at this index(position in the sequence) is local or not, if local it will be 1, otherwise 0.
        mask_local = torch.ones((batch_size, seq_len), dtype=torch.int, device=device)
        num_global_tokens = None
        if has_global:
            assert global_indices.size(0) == batch_size, "the batch size of both input tensor (x) and global_indices must be same"
            assert (torch.all(global_indices<seq_len) and torch.all(0<=global_indices)), "all the values inside a batch in global_batch must be in range [0, seq_len)"
            
            num_global_tokens = global_indices.size(1)
            mask_local[torch.arange(batch_size, device=device).unsqueeze(1), global_indices] = 0
            
        
        mask_local_pad = F.pad(mask_local, (self.pad_size, self.pad_size))  #Output shape: (batch_size, seq_len + 2*pad_size)
        mask_local_unfold = mask_local_pad.unfold(dimension=1, size=self.window_size+1, step=1)[:, :, ::self.dilation]  #Output shape: (batch_size, seq_len, window_size+1)
        #mask_local_unfold: It tells which of the tokens in this window are global. True if the token is local, otherwise False. To be used in local_to_local attention
        
        
        # local attention
        q_local_attn = q_local_interim.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3) #Output shape: (batch_size, num_heads, seq_len, head_dim)
        k_local_attn = k_local_interim.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3)
        v_local_attn = v_local_interim.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3)
        k_pad_local_attn = F.pad(k_local_attn, (0, 0, self.pad_size, self.pad_size))  #Output shape: (batch_size, num_heads, seq_len+ 2*((window_size//2)*dilation), head_dim)
        v_pad_local_attn = F.pad(v_local_attn, (0, 0, self.pad_size, self.pad_size))  #Output shape: (batch_size, num_heads, seq_len+ 2*((window_size//2)*dilation), head_dim)    
        k_unfold_local_attn = k_pad_local_attn.unfold(dimension=2, size=self.window_size*self.dilation+1, step=1)[:, :, :, :, ::self.dilation]  #Output shape: (batch_size, num_heads, seq_len, head_dim, window_size+1)
        v_unfold_local_attn = v_pad_local_attn.unfold(dimension=2, size=self.window_size*self.dilation+1, step=1)[:, :, :, :, ::self.dilation].permute(0, 1, 2, 4, 3)  #Output shape: (batch_size, num_heads, seq_len, window_size+1, head_dim)
        
        #local_to_local attention
        attn_scaled_local_to_local = torch.matmul(q_local_attn.unsqueeze(3), k_unfold_local_attn) / math.sqrt(self.head_dim)  #Output shape: (batch_size, num_heads, seq_len, 1, window_size+1)
        attn_scaled_local_to_local = attn_scaled_local_to_local.squeeze(3) #Output shape: (batch_size, num_heads, seq_len, window_size+1)
        #local to global attention
        if has_global:
            gather_index = global_indices.unsqueeze(2).expand(batch_size, num_global_tokens, self.d_model) #Output shape: (batch_size, num_global_tokens, d_model)
            k_global_select = torch.gather(k_global_interim, dim=1, index=gather_index).view(batch_size, num_global_tokens, self.num_heads, self.head_dim).permute(0,2,1,3)  #Output shape: (batch_size, num_heads, num_global_tokens, head_dim)
            v_global_select = torch.gather(v_global_interim, dim=1, index=gather_index).view(batch_size, num_global_tokens, self.num_heads, self.head_dim).permute(0,2,1,3)  #Output shape: (batch_size, num_heads, num_global_tokens, head_dim)
            v_global_select = v_global_select.unsqueeze(2).expand(batch_size, self.num_heads, seq_len, num_global_tokens, self.head_dim)  #Output shape: (batch_size, num_heads, seq_len, num_global_tokens, head_dim) 
            attn_scaled_local_to_global = torch.matmul(q_local_attn, k_global_select.permute(0, 1, 3, 2)) / math.sqrt(self.head_dim) #Output shape: (batch_size, num_heads, seq_len, num_global_tokens)
        
        
        padding_mask = None
        if mask is None:
            padding_mask = torch.ones((batch_size, seq_len), device = x.device, dtype=torch.int)
        else:
            assert mask.shape == (batch_size, seq_len), "The mask must be 2 dimensional with shape: (batch_size, seq_len)"
            padding_mask = mask
            if padding_mask.dtype != torch.int:
                padding_mask = padding_mask.to(torch.int)
                    
        #padding_mask_local_to_local: It tells which of the tokens in this window are padding. To be used in local_to_local attention
        padding_mask_local_to_local = F.pad(padding_mask, (self.pad_size, self.pad_size))  #Output shape: (batch_size, seq_len+2*(window_size//2)*dilation)
        padding_mask_local_to_local = padding_mask_local_to_local.unfold(dimension=1, size=self.window_size*self.dilation+1, step=1)[:, :, ::self.dilation]  #Output shape: (batch_size, seq_len, window_size+1)
        padding_mask_local_to_local = padding_mask_local_to_local.unsqueeze(1) #Output shape: (batch_size, 1, seq_len, window_size+1)
        
        attn_masked_local_to_local = attn_scaled_local_to_local.masked_fill(padding_mask_local_to_local==0, float('-inf')).masked_fill(mask_local_unfold.unsqueeze(1)==0, float('-inf'))  #Output shape: (batch_size, num_heads, seq_len, window_size +1)
        
        #padding_mask_local_to_global: It tells which of the tokens of all the global tokens are padding.
        padding_mask_local_to_global = torch.ones((batch_size, seq_len), dtype=torch.int, device=device)
        if has_global:
            padding_mask_local_to_global = padding_mask[torch.arange(batch_size, device=device).unsqueeze(1), global_indices] #Output shape: (batch_size, num_global_tokens)
            padding_mask_local_to_global = padding_mask_local_to_global.unsqueeze(1).unsqueeze(1)  #Output shape: (batch_size, 1, 1, num_global_tokens)
        
            attn_masked_local_to_global = attn_scaled_local_to_global.masked_fill(padding_mask_local_to_global==0, float('-inf')) #Output shape: (batch_size, num_heads, seq_len, num_global_tokens)        
            attn_concat_local_attn = torch.cat([attn_masked_local_to_local, attn_masked_local_to_global], dim=-1) #Ouput shape: (batch_size, num_heads, seq_len, window_size+1+num_global_tokens)
            attn_normalized_local_attn = torch.softmax(attn_concat_local_attn, dim=-1).unsqueeze(3) #Output shape: (batch_size, num_heads, seq_len, 1, window_size+1+num_global_tokens)
            final_attn_scores_local_attn = self.dropout(attn_normalized_local_attn)
            
            v_concat_local_attn = torch.cat([v_unfold_local_attn, v_global_select], dim=3) #Output shape: (batch_size, num_heads, seq_len, window_size+num_global_tokens+1, head_dim)
            local_attn_output = torch.matmul(final_attn_scores_local_attn, v_concat_local_attn).squeeze(3) #Output shape: (batch_size, num_heads, seq_len, head_dim)
        else:
            attn_normalized_local_attn = torch.softmax(attn_masked_local_to_local, dim=-1).unsqueeze(3) #Output shape: (batch_size, num_heads, seq_len, 1, window_size+1)
            final_attn_scores_local_attn = self.dropout(attn_normalized_local_attn)
            local_attn_output = torch.matmul(final_attn_scores_local_attn, v_unfold_local_attn).squeeze(3) #Output shape: (batch_size, num_heads, seq_len, head_dim)
        
        #GLobal Attention
        if has_global:
            scatter_index = global_indices.unsqueeze(2).expand(batch_size, num_global_tokens, self.d_model) #Output shape: (batch_size, num_global_tokens, d_model)
            k_global = k_local_interim.scatter(dim=1, index=scatter_index ,src=torch.gather(k_global_interim, dim=1, index=scatter_index))
            v_global = v_local_interim.scatter(dim=1, index=scatter_index, src=torch.gather(v_global_interim, dim=1, index=scatter_index))
            
            q_global_attn = torch.gather(q_global_interim, dim=1, index=scatter_index) #Output shape: (batch_size, num_global_tokens, d_model)
            q_global_attn_select = q_global_attn.view(batch_size, num_global_tokens, self.num_heads, self.head_dim).permute(0,2,1,3) #Output shape: (batch_size, num_heads, num_global_tokens, head_dim)
            k_global_attn = k_global.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3) #Output shape: (batch_size, num_heads, seq_len, head_dim)
            v_global_attn = v_global.view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0,2,1,3) #Output shape: (batch_size, num_heads, seq_len, head_dim)
                
            attn_scaled_global_attn = torch.matmul(q_global_attn_select, k_global_attn.permute(0,1,3,2)) / math.sqrt(self.head_dim)  #Output shape: (batch_size, num_heads, num_global_tokens, seq_len)
            
            padding_mask_global_attn = padding_mask.unsqueeze(1).unsqueeze(1) #Output shape: (batch_size, 1, 1, seq_len)
            
            attn_masked_global_attn = attn_scaled_global_attn.masked_fill(padding_mask_global_attn==0, float('-inf'))
            attn_normalized_global_attn = torch.softmax(attn_masked_global_attn, dim=-1) #Output shape: (batch_size, num_heads, num_global_tokens, seq_len)
            final_attn_scores_global_attn = self.dropout(attn_normalized_global_attn)
            
            global_attn_output = torch.matmul(final_attn_scores_global_attn, v_global_attn)  #output shape: (batch_size, num_heads, num_global_tokens, head_dim)
            
            scatter_index = global_indices.unsqueeze(1).unsqueeze(3).expand(batch_size, self.num_heads, num_global_tokens, self.head_dim) #output shape: (batch_size, num_heads, num_global_tokens, head_dim)
            final_attn_output = local_attn_output.scatter(dim=2, index=scatter_index, src=global_attn_output)  #Output shape: (batch_size, num_heads, seq_len, head_dim)
        else:
            final_attn_output = local_attn_output    
            
        final_attn_concat = final_attn_output.permute(0,2,1,3).contiguous().view(batch_size, seq_len, self.d_model) #Output shape: (batch_size, seq_len, d_model)
        result = self.W_o(final_attn_concat)
        return result