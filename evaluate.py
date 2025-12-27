import torch
import sacrebleu
from data_utils import TranslationDataset
from inference import translate
import json
import argparse
from tqdm import tqdm

def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer_pair = torch.load(args.tokenizers, weights_only=False)
    src_vocab_size = len(tokenizer_pair['src'].vocab)
    tgt_vocab_size = len(tokenizer_pair['tgt'].vocab)
    
    # Rebuild model (should probably be a helper function)
    from rnn_model import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
    from transformer_model import TransformerModel
    
    if args.model_type == 'rnn':
        enc = RNNEncoder(src_vocab_size, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.rnn_cell)
        dec = RNNDecoder(tgt_vocab_size, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.attn_type, args.rnn_cell)
        model = RNNSeq2Seq(enc, dec, device).to(device)
    else:
        model = TransformerModel(src_vocab_size, tgt_vocab_size, args.emb_dim, args.nhead, args.n_layers, args.hid_dim, args.dropout, args.norm_type, args.pos_type).to(device)
        
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    
    hypotheses = []
    references = []
    
    with open(args.test_path, 'r') as f:
        test_data = [json.loads(line) for line in f]
        
    for item in tqdm(test_data, desc="Evaluating"):
        src_text = item['zh']
        ref_text = item['en']
        
        translation = translate(model, tokenizer_pair, src_text, device, args.model_type)
        hypotheses.append(translation)
        references.append([ref_text]) # sacrebleu expects list of lists
        
    bleu = sacrebleu.corpus_bleu(hypotheses, references)
    print(f"BLEU Score: {bleu.score:.2f}")
    return bleu.score

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--tokenizers', type=str, required=True)
    parser.add_argument('--test_path', type=str, required=True)
    
    parser.add_argument('--emb_dim', type=int, default=256)
    parser.add_argument('--hid_dim', type=int, default=512)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--rnn_cell', type=str, default='GRU')
    parser.add_argument('--attn_type', type=str, default='dot')
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--norm_type', type=str, default='layernorm')
    parser.add_argument('--pos_type', type=str, default='absolute')
    
    args = parser.parse_args()
    evaluate(args)
