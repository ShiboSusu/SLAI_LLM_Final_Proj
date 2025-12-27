import json
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

def plot_loss_curves(loss_files, output_dir='./plots'):
    """Plot training and validation loss curves for all models"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    for loss_file in loss_files:
        if not os.path.exists(loss_file):
            print(f"Warning: {loss_file} not found, skipping...")
            continue
            
        with open(loss_file, 'r') as f:
            data = json.load(f)
        
        model_name = Path(loss_file).stem.replace('_loss', '')
        epochs = range(1, len(data['train']) + 1)
        
        ax1.plot(epochs, data['train'], marker='o', label=model_name)
        ax2.plot(epochs, data['valid'], marker='s', label=model_name)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title('Validation Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/loss_curves_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved loss curves to {output_dir}/loss_curves_comparison.png")
    plt.close()

def plot_bleu_comparison(results_dict, output_dir='./plots'):
    """Plot BLEU score comparison across models and beam sizes"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    models = list(results_dict.keys())
    beam_sizes = []
    
    # Extract beam sizes from first model
    if models:
        first_model_results = results_dict[models[0]]
        beam_sizes = sorted([int(k.split('_')[1]) for k in first_model_results.keys() if k.startswith('beam_')])
    
    x = np.arange(len(beam_sizes))
    width = 0.8 / len(models)
    
    for i, model_name in enumerate(models):
        bleu_scores = []
        for beam_size in beam_sizes:
            key = f"beam_{beam_size}"
            if key in results_dict[model_name]:
                bleu_scores.append(results_dict[model_name][key]['bleu'])
            else:
                bleu_scores.append(0)
        
        ax.bar(x + i * width, bleu_scores, width, label=model_name)
    
    ax.set_xlabel('Beam Size')
    ax.set_ylabel('BLEU Score')
    ax.set_title('BLEU Score Comparison Across Models and Beam Sizes')
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(beam_sizes)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/bleu_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved BLEU comparison to {output_dir}/bleu_comparison.png")
    plt.close()

def plot_inference_time(results_dict, output_dir='./plots'):
    """Plot inference time comparison"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(results_dict.keys())
    
    for model_name in models:
        beam_sizes = []
        times = []
        
        for key, value in results_dict[model_name].items():
            if key.startswith('beam_'):
                beam_size = int(key.split('_')[1])
                beam_sizes.append(beam_size)
                times.append(value['inference_time'])
        
        # Sort by beam size
        sorted_pairs = sorted(zip(beam_sizes, times))
        beam_sizes, times = zip(*sorted_pairs) if sorted_pairs else ([], [])
        
        ax.plot(beam_sizes, times, marker='o', label=model_name, linewidth=2)
    
    ax.set_xlabel('Beam Size')
    ax.set_ylabel('Inference Time (seconds)')
    ax.set_title('Inference Time vs Beam Size')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/inference_time_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved inference time comparison to {output_dir}/inference_time_comparison.png")
    plt.close()

def create_summary_table(results_dict, loss_files, output_file='./results_summary.md'):
    """Create a markdown summary table of all results"""
    
    with open(output_file, 'w') as f:
        f.write("# Model Evaluation Summary\n\n")
        
        # Training Loss Summary
        f.write("## Training Summary\n\n")
        f.write("| Model | Final Train Loss | Final Valid Loss | Best Valid Loss | Epochs |\n")
        f.write("|-------|------------------|------------------|-----------------|--------|\n")
        
        for loss_file in loss_files:
            if not os.path.exists(loss_file):
                continue
            
            with open(loss_file, 'r') as lf:
                data = json.load(lf)
            
            model_name = Path(loss_file).stem.replace('_loss', '')
            final_train = data['train'][-1]
            final_valid = data['valid'][-1]
            best_valid = min(data['valid'])
            epochs = len(data['train'])
            
            f.write(f"| {model_name} | {final_train:.4f} | {final_valid:.4f} | {best_valid:.4f} | {epochs} |\n")
        
        # BLEU Score Summary
        f.write("\n## BLEU Score Summary\n\n")
        f.write("| Model | Beam=1 | Beam=3 | Beam=5 | Best BLEU |\n")
        f.write("|-------|--------|--------|--------|----------|\n")
        
        for model_name, results in results_dict.items():
            beam_scores = {}
            for key, value in results.items():
                if key.startswith('beam_'):
                    beam_size = int(key.split('_')[1])
                    beam_scores[beam_size] = value['bleu']
            
            beam1 = beam_scores.get(1, 0)
            beam3 = beam_scores.get(3, 0)
            beam5 = beam_scores.get(5, 0)
            best = max(beam_scores.values()) if beam_scores else 0
            
            f.write(f"| {model_name} | {beam1:.2f} | {beam3:.2f} | {beam5:.2f} | {best:.2f} |\n")
        
        # Inference Speed Summary
        f.write("\n## Inference Speed Summary (samples/second)\n\n")
        f.write("| Model | Beam=1 | Beam=3 | Beam=5 |\n")
        f.write("|-------|--------|--------|--------|\n")
        
        for model_name, results in results_dict.items():
            speeds = {}
            for key, value in results.items():
                if key.startswith('beam_'):
                    beam_size = int(key.split('_')[1])
                    speeds[beam_size] = value.get('samples_per_second', 0)
            
            speed1 = speeds.get(1, 0)
            speed3 = speeds.get(3, 0)
            speed5 = speeds.get(5, 0)
            
            f.write(f"| {model_name} | {speed1:.2f} | {speed3:.2f} | {speed5:.2f} |\n")
    
    print(f"Saved summary table to {output_file}")

def main():
    # Find all loss files
    loss_files = [
        'rnn_multi_loss.json',
        'rnn_additive_loss.json',
        'trans_base_loss.json',
        'trans_rel_loss.json',
        'trans_rmsnorm_loss.json'
    ]
    
    # Plot loss curves
    plot_loss_curves(loss_files)
    
    # Find all evaluation result files
    eval_files = [
        'rnn_multi_evaluation_results.json',
        'rnn_additive_evaluation_results.json',
        'trans_base_evaluation_results.json',
        'trans_rel_evaluation_results.json',
        'trans_rmsnorm_evaluation_results.json'
    ]
    
    # Load evaluation results
    results_dict = {}
    for eval_file in eval_files:
        if os.path.exists(eval_file):
            with open(eval_file, 'r') as f:
                model_name = Path(eval_file).stem.replace('_evaluation_results', '')
                results_dict[model_name] = json.load(f)
    
    if results_dict:
        plot_bleu_comparison(results_dict)
        plot_inference_time(results_dict)
        create_summary_table(results_dict, loss_files)
    else:
        print("No evaluation results found. Run comprehensive_evaluate.py first.")

if __name__ == "__main__":
    main()
