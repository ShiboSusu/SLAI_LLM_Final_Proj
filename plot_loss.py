import json
import matplotlib.pyplot as plt
import os
import sys

def plot_losses(json_files, output_path="loss_plot.png"):
    plt.figure(figsize=(10, 6))
    for json_file in json_files:
        if not os.path.exists(json_file):
            print(f"File {json_file} not found.")
            continue
        with open(json_file, 'r') as f:
            data = json.load(f)
        label = os.path.basename(json_file).replace('_loss.json', '')
        plt.plot(data['train'], label=f"{label} (train)", linestyle='--')
        plt.plot(data['valid'], label=f"{label} (valid)")
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_loss.py <json_file1> <json_file2> ...")
    else:
        plot_losses(sys.argv[1:])
