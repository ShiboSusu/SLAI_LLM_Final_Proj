import json
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

def analyze_results():
    results = {}
    
    # Load all evaluation results
    for result_file in glob.glob("*_evaluation_results.json"):
        model_name = result_file.replace("_evaluation_results.json", "")
        with open(result_file, 'r') as f:
            full_results = json.load(f)
            # Find best beam result
            best_bleu = 0
            best_beam = ""
            for beam, metrics in full_results.items():
                if metrics['bleu'] > best_bleu:
                    best_bleu = metrics['bleu']
                    best_beam = beam
            
            results[model_name] = {
                "full_results": full_results,
                "best_bleu": best_bleu,
                "best_beam": best_beam
            }

    # Generate Summary Markdown
    with open("results_summary.md", "w") as f:
        f.write("# Model Evaluation Summary\n\n")
        f.write("## BLEU Score Comparison\n\n")
        f.write("| Model | Best BLEU | Beam Size | Speed (samples/sec) |\n")
        f.write("|-------|-----------|-----------|---------------------|\n")
        
        for model, data in sorted(results.items(), key=lambda x: x[1]['best_bleu'], reverse=True):
            best_beam = data['best_beam']
            metrics = data['full_results'][best_beam]
            f.write(f"| {model} | {metrics['bleu']:.2f} | {best_beam} | {metrics['samples_per_second']:.2f} |\n")
            
    print("Updated results_summary.md")

    # Prepare data for plotting
    models = []
    bleu_scores = []
    inference_times = []
    
    for model, data in results.items():
        best_beam = data['best_beam']
        metrics = data['full_results'][best_beam]
        models.append(model)
        bleu_scores.append(metrics['bleu'])
        inference_times.append(metrics['samples_per_second'])

    # 1. BLEU Score Comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(x=models, y=bleu_scores)
    plt.title("Best BLEU Score by Model")
    plt.ylabel("BLEU Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/bleu_comparison.png")
    plt.close()

    # 2. Inference Speed Comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(x=models, y=inference_times)
    plt.title("Inference Speed (Samples/Second)")
    plt.ylabel("Samples per Second")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("plots/inference_time_comparison.png")
    plt.close()

    print("Generated plots in plots/")
    
if __name__ == "__main__":
    if not os.path.exists("plots"):
        os.makedirs("plots")
    analyze_results()
