
import torch
import transformers
import jieba
import sacrebleu
import matplotlib
import seaborn
import tqdm
import pandas
import sentencepiece

print("All libraries imported successfully.")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
