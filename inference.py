import torch
import argparse
from data_utils import SimpleTokenizer
from rnn_model import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
from transformer_model import TransformerModel
import sys

def translate(model, tokenizer_pair, sentence, device, model_type='rnn', max_len=50, beam_size=1):
    model.eval()
    src_tokenizer = tokenizer_pair['src']
    tgt_tokenizer = tokenizer_pair['tgt']
    
    src_ids = src_tokenizer.encode(sentence, add_special_tokens=True)
    src_tensor = torch.LongTensor(src_ids).unsqueeze(0).to(device)
    
    with torch.no_grad():
        if beam_size == 1:
            # Greedy decoding
            if model_type == 'rnn':
                encoder_outputs, hidden = model.encoder(src_tensor)
                trg_indices = [tgt_tokenizer.bos_token_id]
                for i in range(max_len):
                    trg_tensor = torch.LongTensor([trg_indices[-1]]).to(device)
                    output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs)
                    top1 = output.argmax(1).item()
                    trg_indices.append(top1)
                    if top1 == tgt_tokenizer.eos_token_id:
                        break
            else:
                # Transformer greedy decoding
                trg_indices = [tgt_tokenizer.bos_token_id]
                for i in range(max_len):
                    trg_tensor = torch.LongTensor(trg_indices).unsqueeze(0).to(device)
                    output = model(src_tensor, trg_tensor)
                    top1 = output.argmax(2)[:, -1].item()
                    trg_indices.append(top1)
                    if top1 == tgt_tokenizer.eos_token_id:
                        break
        else:
            # Beam search decoding
            trg_indices = beam_search(model, src_tensor, tgt_tokenizer, device, model_type, max_len, beam_size)
                    
    return tgt_tokenizer.decode(trg_indices)

def beam_search(model, src_tensor, tgt_tokenizer, device, model_type, max_len, beam_size):
    """Beam search decoding for both RNN and Transformer models"""
    
    if model_type == 'rnn':
        encoder_outputs, hidden = model.encoder(src_tensor)
        
        # Initialize beams: [(sequence, score, hidden_state)]
        beams = [([tgt_tokenizer.bos_token_id], 0.0, hidden)]
        
        for step in range(max_len):
            candidates = []
            
            for seq, score, h in beams:
                if seq[-1] == tgt_tokenizer.eos_token_id:
                    candidates.append((seq, score, h))
                    continue
                
                trg_tensor = torch.LongTensor([seq[-1]]).to(device)
                output, new_hidden = model.decoder(trg_tensor, h, encoder_outputs)
                log_probs = torch.log_softmax(output, dim=1)
                
                # Get top beam_size candidates
                top_log_probs, top_indices = log_probs.topk(beam_size)
                
                for i in range(beam_size):
                    new_seq = seq + [top_indices[0, i].item()]
                    new_score = score + top_log_probs[0, i].item()
                    candidates.append((new_seq, new_score, new_hidden))
            
            # Select top beam_size candidates
            candidates.sort(key=lambda x: x[1] / len(x[0]), reverse=True)  # Normalize by length
            beams = candidates[:beam_size]
            
            # Check if all beams ended
            if all(seq[-1] == tgt_tokenizer.eos_token_id for seq, _, _ in beams):
                break
        
        # Return best sequence
        return beams[0][0]
    
    else:  # Transformer
        # Initialize beams: [(sequence, score)]
        beams = [([tgt_tokenizer.bos_token_id], 0.0)]
        
        for step in range(max_len):
            candidates = []
            
            for seq, score in beams:
                if seq[-1] == tgt_tokenizer.eos_token_id:
                    candidates.append((seq, score))
                    continue
                
                trg_tensor = torch.LongTensor(seq).unsqueeze(0).to(device)
                output = model(src_tensor, trg_tensor)
                log_probs = torch.log_softmax(output[:, -1, :], dim=1)
                
                # Get top beam_size candidates
                top_log_probs, top_indices = log_probs.topk(beam_size)
                
                for i in range(beam_size):
                    new_seq = seq + [top_indices[0, i].item()]
                    new_score = score + top_log_probs[0, i].item()
                    candidates.append((new_seq, new_score))
            
            # Select top beam_size candidates
            candidates.sort(key=lambda x: x[1] / len(x[0]), reverse=True)  # Normalize by length
            beams = candidates[:beam_size]
            
            # Check if all beams ended
            if all(seq[-1] == tgt_tokenizer.eos_token_id for seq, _ in beams):
                break
        
        # Return best sequence
        return beams[0][0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True, choices=['rnn', 'transformer'])
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--tokenizers', type=str, required=True)
    parser.add_argument('--sentence', type=str, help='Chinese sentence to translate')
    
    # Needs to match training config
    parser.add_argument('--emb_dim', type=int, default=256)
    parser.add_argument('--hid_dim', type=int, default=512)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--rnn_cell', type=str, default='GRU')
    parser.add_argument('--attn_type', type=str, default='dot')
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--norm_type', type=str, default='layernorm')
    parser.add_argument('--pos_type', type=str, default='absolute')
    parser.add_argument('--beam_size', type=int, default=1, help='Beam size for beam search (1=greedy)')
    
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    tokenizer_pair = torch.load(args.tokenizers, weights_only=False)
    src_vocab_size = len(tokenizer_pair['src'].vocab)
    tgt_vocab_size = len(tokenizer_pair['tgt'].vocab)
    
    if args.model_type == 'rnn':
        enc = RNNEncoder(src_vocab_size, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.rnn_cell)
        dec = RNNDecoder(tgt_vocab_size, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.attn_type, args.rnn_cell)
        model = RNNSeq2Seq(enc, dec, device).to(device)
    else:
        model = TransformerModel(src_vocab_size, tgt_vocab_size, args.emb_dim, args.nhead, args.n_layers, args.hid_dim, args.dropout, args.norm_type, args.pos_type).to(device)
        
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    
    if args.sentence:
        translation = translate(model, tokenizer_pair, args.sentence, device, args.model_type, beam_size=args.beam_size)
        print(f"ZH: {args.sentence}")
        print(f"EN: {translation}")
    else:
        # Interactive mode
        while True:
            line = sys.stdin.readline()
            if not line: break
            line = line.strip()
            if not line: continue
            translation = translate(model, tokenizer_pair, line, device, args.model_type, beam_size=args.beam_size)
            print(f"Translated: {translation}")
