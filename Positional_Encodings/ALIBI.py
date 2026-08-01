import torch

def alibi_encoding(seq_len: int, num_heads: int) -> torch.Tensor:
    """
    Generate ALiBi (Attention with Linear Biases) positional encodings for 1D sequences.

    Args:
        seq_len (int): The length of the input sequence.
        num_heads (int): The number of attention heads.


    Returns:
        torch.Tensor: A tensor of shape (h, seq_len, seq_len) containing the ALiBi positional encodings.
   """
    h = num_heads
    n = seq_len
    
    with torch.no_grad():
        head_slopes = torch.tensor([8/h]).repeat(h)
        positions = torch.arange(h).unsqueeze(1)
        head_slopes = head_slopes.unsqueeze(1) * positions
        head_slopes = 1 / torch.pow(2, head_slopes)
        
        rel_pos = torch.zeros(n, n)
        for i in range(0, n):
            count = 1
            for j in range(i+1, n):
                rel_pos[i, j] = count
                count += 1
                
        pos_embeds = rel_pos.permute(1, 0) + rel_pos
        
        pos_embeds = torch.mul(pos_embeds.unsqueeze(0).repeat(h, 1, 1), head_slopes.unsqueeze(2))
    
    return pos_embeds
    
    