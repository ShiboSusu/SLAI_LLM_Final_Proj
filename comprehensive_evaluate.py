import torch
import sacrebleu
from data_utils import TranslationDataset
from inference import translate, beam_search
import json
import argparse
from tqdm import tqdm
import time
from rnn_model import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
from transformer_model import TransformerModel

def evaluate_model(args):
    """Comprehensive evaluation with multiple metrics and beam search comparison"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load tokenizers
    tokenizer_pair = torch.load(args.tokenizers, weights_only=False)
    src_vocab_size = len(tokenizer_pair['src'].vocab)
    tgt_vocab_size = len(tokenizer_pair['tgt'].vocab)
    
    # Build model
    if args.model_type == 'rnn':
        enc = RNNEncoder(src_vocab_size, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.rnn_cell)
        dec = RNNDecoder(tgt_vocab_size, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.attn_type, args.rnn_cell)
        model = RNNSeq2Seq(enc, dec, device).to(device)
    else:
        model = TransformerModel(src_vocab_size, tgt_vocab_size, args.emb_dim, args.nhead, args.n_layers, args.hid_dim, args.dropout, args.norm_type, args.pos_type).to(device)
        
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    
    # Load test data
    with open(args.test_path, 'r') as f:
        test_data = [json.loads(line) for line in f]
    
    if args.max_samples:
        test_data = test_data[:args.max_samples]
    
    results = {}
    
    # Evaluate with different beam sizes
    for beam_size in args.beam_sizes:
        print(f"\n{'='*60}")
        print(f"Evaluating with beam size: {beam_size}")
        print(f"{'='*60}")
        
        hypotheses = []
        references = []
        start_time = time.time()
        
        for item in tqdm(test_data, desc=f"Beam={beam_size}"):
            src_text = item['zh']
            ref_text = item['en']
            
            translation = translate(model, tokenizer_pair, src_text, device, args.model_type, beam_size=beam_size)
            hypotheses.append(translation)
            references.append([ref_text])
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        # Calculate BLEU score
        bleu = sacrebleu.corpus_bleu(hypotheses, references)
        
        # Calculate chrF score
        chrf = sacrebleu.corpus_chrf(hypotheses, references)
        
        results[f"beam_{beam_size}"] = {
            "bleu": bleu.score,
            "chrf": chrf.score,
            "inference_time": inference_time,
            "samples_per_second": len(test_data) / inference_time
        }
        
        print(f"BLEU Score: {bleu.score:.2f}")
        print(f"chrF Score: {chrf.score:.2f}")
        print(f"Inference Time: {inference_time:.2f}s")
        print(f"Speed: {len(test_data) / inference_time:.2f} samples/sec")
        
        # Save sample translations
        if args.save_samples:
            sample_file = args.checkpoint.replace('.pt', f'_beam{beam_size}_samples.txt')
            with open(sample_file, 'w', encoding='utf-8') as f:
                for i in range(min(20, len(test_data))):
                    f.write(f"Source: {test_data[i]['zh']}\n")
                    f.write(f"Reference: {test_data[i]['en']}\n")
                    f.write(f"Hypothesis: {hypotheses[i]}\n")
                    f.write("-" * 80 + "\n")
            print(f"Saved sample translations to {sample_file}")
    
    # Save results
    results_file = args.checkpoint.replace('.pt', '_evaluation_results.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved evaluation results to {results_file}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, required=True, choices=['rnn', 'transformer'])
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
    
    parser.add_argument('--beam_sizes', type=int, nargs='+', default=[1, 3, 5], help='List of beam sizes to evaluate')
    parser.add_argument('--max_samples', type=int, default=None, help='Maximum number of samples to evaluate')
    parser.add_argument('--save_samples', action='store_true', help='Save sample translations')
    
    args = parser.parse_args()
    evaluate_model(args)
