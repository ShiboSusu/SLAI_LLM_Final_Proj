import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, n_layers, dropout, rnn_type='GRU'):
        super().__init__()
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.embedding = nn.Embedding(input_dim, emb_dim)
        if rnn_type == 'GRU':
            self.rnn = nn.GRU(emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        else:
            self.rnn = nn.LSTM(emb_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))
        # outputs: [batch_size, src_len, hid_dim]
        # hidden: [n_layers, batch_size, hid_dim] (for GRU)
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden

class Attention(nn.Module):
    def __init__(self, hid_dim, attn_type='dot'):
        super().__init__()
        self.attn_type = attn_type
        if attn_type == 'additive':
            self.attn = nn.Linear(hid_dim * 2, hid_dim)
            self.v = nn.Linear(hid_dim, 1, bias=False)
        elif attn_type == 'multiplicative':
            self.attn = nn.Linear(hid_dim, hid_dim)

    def forward(self, hidden, encoder_outputs):
        # hidden: [batch_size, hid_dim] (last layer hidden state)
        # encoder_outputs: [batch_size, src_len, hid_dim]
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        if self.attn_type == 'dot':
            # dot product: hidden . encoder_outputs^T
            # hidden: [batch_size, 1, hid_dim]
            hidden = hidden.unsqueeze(1)
            # energy: [batch_size, 1, src_len]
            energy = torch.bmm(hidden, encoder_outputs.transpose(1, 2))
        
        elif self.attn_type == 'multiplicative':
            # multiplicative: hidden . W . encoder_outputs^T
            # hidden: [batch_size, 1, hid_dim]
            hidden = hidden.unsqueeze(1)
            # W_hidden: [batch_size, 1, hid_dim]
            W_hidden = self.attn(hidden)
            # energy: [batch_size, 1, src_len]
            energy = torch.bmm(W_hidden, encoder_outputs.transpose(1, 2))
            
        elif self.attn_type == 'additive':
            # additive: v^T . tanh(W . [hidden; encoder_outputs])
            # hidden_expanded: [batch_size, src_len, hid_dim]
            hidden_expanded = hidden.unsqueeze(1).repeat(1, src_len, 1)
            # combined: [batch_size, src_len, hid_dim * 2]
            combined = torch.cat((hidden_expanded, encoder_outputs), dim=2)
            # energy: [batch_size, src_len, 1]
            energy = self.v(torch.tanh(self.attn(combined)))
            energy = energy.squeeze(2).unsqueeze(1) # [batch_size, 1, src_len]
            
        return F.softmax(energy, dim=2)

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, n_layers, dropout, attn_type='dot', rnn_type='GRU'):
        super().__init__()
        self.output_dim = output_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.rnn_type = rnn_type
        
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.attention = Attention(hid_dim, attn_type)
        
        if rnn_type == 'GRU':
            self.rnn = nn.GRU(emb_dim + hid_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
        else:
            self.rnn = nn.LSTM(emb_dim + hid_dim, hid_dim, n_layers, dropout=dropout, batch_first=True)
            
        self.fc_out = nn.Linear(emb_dim + hid_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs):
        # input: [batch_size]
        # hidden: [n_layers, batch_size, hid_dim] or (h, c)
        # encoder_outputs: [batch_size, src_len, hid_dim]
        
        input = input.unsqueeze(1) # [batch_size, 1]
        embedded = self.dropout(self.embedding(input)) # [batch_size, 1, emb_dim]
        
        # Use top layer hidden state for attention
        if self.rnn_type == 'GRU':
            h_top = hidden[-1]
        else:
            h_top = hidden[0][-1]
            
        a = self.attention(h_top, encoder_outputs) # [batch_size, 1, src_len]
        weighted = torch.bmm(a, encoder_outputs) # [batch_size, 1, hid_dim]
        
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, hidden = self.rnn(rnn_input, hidden)
        
        # output: [batch_size, 1, hid_dim]
        prediction = self.fc_out(torch.cat((output, weighted, embedded), dim=2).squeeze(1))
        
        return prediction, hidden

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]
        
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        encoder_outputs, hidden = self.encoder(src)
        
        input = trg[:, 0]
        
        for t in range(1, trg_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, t] if teacher_force else top1
            
        return outputs

if __name__ == "__main__":
    # Smoke test
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    enc = Encoder(100, 32, 64, 2, 0.1, 'GRU')
    dec = Decoder(100, 32, 64, 2, 0.1, 'dot', 'GRU')
    model = Seq2Seq(enc, dec, device).to(device)
    
    src = torch.randint(0, 100, (4, 10)).to(device)
    trg = torch.randint(0, 100, (4, 12)).to(device)
    
    out = model(src, trg)
    print("Output shape:", out.shape)
