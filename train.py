import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data_utils import TranslationDataset, SimpleTokenizer, pad_collate_fn
from rnn_model import Encoder as RNNEncoder, Decoder as RNNDecoder, Seq2Seq as RNNSeq2Seq
from transformer_model import TransformerModel
import argparse
import os
import json
from tqdm import tqdm
import time
import numpy as np

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    with open(args.train_path, 'r') as f:
        train_lines = [json.loads(l) for l in f.readlines()]
    zh_texts = [l['zh'] for l in train_lines]
    en_texts = [l['en'] for l in train_lines]

    src_tokenizer = SimpleTokenizer(lang='zh')
    src_tokenizer.build_vocab(zh_texts)
    tgt_tokenizer = SimpleTokenizer(lang='en')
    tgt_tokenizer.build_vocab(en_texts)

    train_dataset = TranslationDataset(args.train_path, src_tokenizer, tgt_tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: pad_collate_fn(b, src_tokenizer.pad_token_id))

    valid_dataset = TranslationDataset(args.valid_path, src_tokenizer, tgt_tokenizer)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, collate_fn=lambda b: pad_collate_fn(b, src_tokenizer.pad_token_id))

    input_dim = len(src_tokenizer.vocab)
    output_dim = len(tgt_tokenizer.vocab)

    if args.model_type == 'rnn':
        enc = RNNEncoder(input_dim, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.rnn_cell)
        dec = RNNDecoder(output_dim, args.emb_dim, args.hid_dim, args.n_layers, args.dropout, args.attn_type, args.rnn_cell)
        model = RNNSeq2Seq(enc, dec, device).to(device)
    else:
        model = TransformerModel(input_dim, output_dim, args.emb_dim, args.nhead, args.n_layers, args.hid_dim, args.dropout, args.norm_type, args.pos_type).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=src_tokenizer.pad_token_id)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)

    best_valid_loss = float('inf')
    loss_history = {"train": [], "valid": []}
    patience_counter = 0
    patience = args.patience if hasattr(args, 'patience') else 3
    
    start_time = time.time()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        for src, tgt in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            
            if args.model_type == 'rnn':
                output = model(src, tgt, teacher_forcing_ratio=args.teacher_forcing_ratio)
            else:
                output = model(src, tgt[:, :-1])
            
            if args.model_type == 'rnn':
                output_dim = output.shape[-1]
                output = output[:, 1:].reshape(-1, output_dim)
                tgt = tgt[:, 1:].reshape(-1)
            else:
                output_dim = output.shape[-1]
                output = output.reshape(-1, output_dim)
                tgt = tgt[:, 1:].reshape(-1)
                
            loss = criterion(output, tgt)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            epoch_loss += loss.item()
            
        model.eval()
        valid_loss = 0
        with torch.no_grad():
            for src, tgt in valid_loader:
                src, tgt = src.to(device), tgt.to(device)
                if args.model_type == 'rnn':
                    output = model(src, tgt, teacher_forcing_ratio=0)
                    output_dim = output.shape[-1]
                    output = output[:, 1:].reshape(-1, output_dim)
                    tgt = tgt[:, 1:].reshape(-1)
                else:
                    output = model(src, tgt[:, :-1])
                    output_dim = output.shape[-1]
                    output = output.reshape(-1, output_dim)
                    tgt = tgt[:, 1:].reshape(-1)
                
                loss = criterion(output, tgt)
                valid_loss += loss.item()
        
        avg_train_loss = epoch_loss / len(train_loader)
        avg_valid_loss = valid_loss / len(valid_loader)
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Valid Loss: {avg_valid_loss:.4f}")
        
        loss_history["train"].append(avg_train_loss)
        loss_history["valid"].append(avg_valid_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_valid_loss)
        
        # Early stopping and checkpoint saving
        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            patience_counter = 0
            save_name = args.save_path if args.save_path else f"best_{args.model_type}_model.pt"
            torch.save(model.state_dict(), save_name)
            print(f"✓ Saved best model with validation loss: {best_valid_loss:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epoch(s)")
            
        # Save loss history
        history_name = args.save_path.replace('.pt', '_loss.json') if args.save_path else f"{args.model_type}_loss.json"
        with open(history_name, 'w') as f:
            json.dump(loss_history, f)
            
        # Early stopping check
        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
            
    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds")

    # Save tokenizers
    tok_save_name = args.save_path.replace('.pt', '_tokenizers.pt') if args.save_path else f"{args.model_type}_tokenizers.pt"
    torch.save({'src': src_tokenizer, 'tgt': tgt_tokenizer}, tok_save_name)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='rnn', choices=['rnn', 'transformer'])
    parser.add_argument('--train_path', type=str, required=True)
    parser.add_argument('--valid_path', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--emb_dim', type=int, default=256)
    parser.add_argument('--hid_dim', type=int, default=512)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    # RNN specific
    parser.add_argument('--rnn_cell', type=str, default='GRU', choices=['GRU', 'LSTM'])
    parser.add_argument('--attn_type', type=str, default='dot', choices=['dot', 'multiplicative', 'additive'])
    parser.add_argument('--teacher_forcing_ratio', type=float, default=0.5)
    # Transformer specific
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--norm_type', type=str, default='layernorm', choices=['layernorm', 'rmsnorm'])
    parser.add_argument('--pos_type', type=str, default='absolute', choices=['absolute', 'relative'])
    parser.add_argument('--save_path', type=str, default=None)
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    
    args = parser.parse_args()
    train(args)
