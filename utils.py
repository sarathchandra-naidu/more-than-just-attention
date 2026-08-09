from torch import nn
import torch
from torch.distributions.uniform import Uniform
from typing import Optional, Literal
import math


class Dropout(nn.Module):
    def __init__(self, p: Optional[float] = 0.5):
        super().__init__()
        if p<0 or p>=1:
            raise ValueError("The prob value must be between o and 1")
        self.p = p
    
    def forward(self, x: torch.Tensor):
        if not self.training or self.p == 0:
            return x
        keep_probab = 1.0-self.p
        mask = (torch.rand_like(x)<keep_probab).float()
        return (x*mask) / keep_probab
    

class Linear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, initialization_strategy: Literal["xavier_uniform", "he_uniform", "LeCun_uniform"]="xavier_uniform", bias: bool=True):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.initialization_strategy = initialization_strategy
        self.weight = nn.Parameter(torch.empty((in_dim, out_dim)))
        self.bias = None
        if bias:
            self.bias=nn.Parameter(torch.zeros((out_dim,)))
        self.initialize_params()
     
    def forward(self, x: torch.Tensor):
        assert x.dim()> 1, f"The dimensions of input tensor must be more than 1"
        assert x.shape[-1] == self.in_dim, f"The last dimension of input tensor must be of size ({self.in_dim},)"
        res = x @ self.weight
        if self.bias is not None:
            res += self.bias
        return res
            
    def initialize_params(self):
        with torch.no_grad():
            if self.initialization_strategy == "LeCun_uniform":
                a = math.sqrt(3/self.in_dim)
                self.weight.uniform_(-a, a)
            elif self.initialization_strategy=="xavier_uniform":
                a = math.sqrt(6/(self.in_dim+self.out_dim))
                self.weight.uniform_(-a, a)
            elif self.initialization_strategy == "he_uniform":
                raise NotImplementedError("The he initialization is not implemented")
        

class LayerNormalization(nn.Module):
    """The class impelements Layer Normalization"""
    def __init__(self, d_model:int, eps:Optional[float]=1e-6, bias: Optional[bool] = True):
        super().__init__()
        self.d_model = d_model
        self.eps=eps
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.bias=bias
        if bias:
            self.beta = nn.Parameter(torch.zeros(d_model))
        
        
    def forward(self, x: torch.Tensor):
        var_, mean_ = torch.var_mean(x, dim=-1, keepdim=True, correction=0)
        res = (x - mean_)/torch.sqrt(var_ + self.eps)
        res = self.gamma * res
        if self.bias:
            res = res+self.beta
        return res
   