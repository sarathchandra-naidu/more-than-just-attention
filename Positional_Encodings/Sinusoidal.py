import torch

def sinusoidal_encoding(seq_len: int, embed_dim: int) -> torch.Tensor:
    """Generate sinusoidal positional encodings with dimensions (seq_len, embed_dim).
    The input token dimensions have to be even
    
    Args:
        seq_len (int): The length of the input sequence.
        embed_dim (int): The dimensionality of the embeddings.
    
    Returns:
        torch.Tensor: A tensor of shape (seq_len, embed_dim) containing the sinusoidal positional encodings.
    """
    d = embed_dim
    if d%2 !=0:
        raise ValueError("This do not support odd embedding dimensions. Please use an even embedding dimension.")
    
    with torch.no_grad():
        freqs = torch.tensor([2/d]).repeat(seq_len, embed_dim)
        dims = torch.arange(d).unsqueeze(0)
        freqs = dims * freqs
        freqs = torch.pow(10000, freqs)
        
        positions = torch.arange(seq_len).unsqueeze(1)
        freqs = positions / freqs
        
        freqs = freqs.unsqueeze(1)
        freqs = freqs.reshape(seq_len, d//2, 2)
        
        pos_embeds_sin, pos_embeds_cos = torch.sin(freqs[:,:,0]), torch.cos(freqs[:,:,1])
        pos_embeds = torch.cat([pos_embeds_sin, pos_embeds_cos], dim=-1)
    
    return pos_embeds
    