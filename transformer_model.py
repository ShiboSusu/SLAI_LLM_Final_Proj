import torch
import torch.nn as nn
import math

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) # Added for compatibility

    def forward(self, x):
        norm = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight + self.bias

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, nhead=8, num_layers=4, dim_feedforward=1024, dropout=0.1, norm_type='layernorm', pos_type='absolute'):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_type = pos_type
        
        if pos_type == 'absolute':
            self.pos_encoder = PositionalEncoding(d_model)
            self.pos_decoder = PositionalEncoding(d_model)
        else:
            self.pos_encoder = nn.Identity()
            self.pos_decoder = nn.Identity()
            
        # Custom Transformer to allow different normalization and relative positional encoding
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True)
        
        if norm_type == 'rmsnorm':
            encoder_layer.norm1 = RMSNorm(d_model)
            encoder_layer.norm2 = RMSNorm(d_model)
            decoder_layer.norm1 = RMSNorm(d_model)
            decoder_layer.norm2 = RMSNorm(d_model)
            decoder_layer.norm3 = RMSNorm(d_model)
            
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def get_alibi_mask(self, sz1, sz2, device):
        # Simplified ALiBi: Use one slope for all heads for compatibility with nn.Transformer mask
        # mask[i, j] = -|i - j|
        m = 0.1 # Slope
        positions1 = torch.arange(sz1, device=device).unsqueeze(1)
        positions2 = torch.arange(sz2, device=device).unsqueeze(0)
        mask = -m * torch.abs(positions1 - positions2).float()
        return mask

    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, tgt, src_padding_mask=None, tgt_padding_mask=None):
        src_emb = self.pos_encoder(self.src_embedding(src))
        tgt_emb = self.pos_decoder(self.tgt_embedding(tgt))
        
        tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(src.device)
        src_mask = None
        memory_mask = None
        
        if self.pos_type == 'relative':
            # Add ALiBi bias to masks
            src_mask = self.get_alibi_mask(src.size(1), src.size(1), src.device)
            # tgt_mask is already causal (-inf), we add ALiBi to it
            rel_tgt_mask = self.get_alibi_mask(tgt.size(1), tgt.size(1), tgt.device)
            tgt_mask = tgt_mask + rel_tgt_mask
            memory_mask = self.get_alibi_mask(tgt.size(1), src.size(1), src.device)
        
        # Transformer forward pass
        enc_output = self.encoder(src_emb, mask=src_mask, src_key_padding_mask=src_padding_mask)
        output = self.decoder(tgt_emb, enc_output, tgt_mask=tgt_mask, 
                              memory_mask=memory_mask,
                              tgt_key_padding_mask=tgt_padding_mask,
                              memory_key_padding_mask=src_padding_mask)
        
        return self.fc_out(output)

if __name__ == "__main__":
    # Smoke test
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransformerModel(100, 100).to(device)
    src = torch.randint(0, 100, (4, 10)).to(device)
    tgt = torch.randint(0, 100, (4, 12)).to(device)
    out = model(src, tgt)
    print("Output shape:", out.shape)
