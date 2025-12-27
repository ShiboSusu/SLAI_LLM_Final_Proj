# NLP Project: Chinese–English Machine Translation Analysis

## 1. Model Architectures

### RNN-based NMT
- **Encoder**: 2-layer unidirectional GRU.
- **Decoder**: 2-layer unidirectional GRU with Attention.
- **Attention Variants**: Dot-product, Multiplicative, Additive.
- **Key Features**: Supports Teacher Forcing and various decoding strategies.

### Transformer-based NMT
- **Encoder-Decoder**: Standard Transformer architecture.
- **Ablation Support**: Absolute vs. Relative Positional Encoding, LayerNorm vs. RMSNorm.
- **Optimization**: Adam optimizer with cross-entropy loss.

### Pretrained model: T5
- **Baseline**: Fine-tuned `t5-small` using the Hugging Face `transformers` library to compare against models trained from scratch.

## 2. Experimental Results

| Model Type | Config | BLEU Score | Valid Loss (best) | Training Time |
|------------|--------|------------|-------------------|---------------|
| RNN (Dot-Product) | 4.14 | 5.86 | 50 mins |
| RNN (Additive) | 2.73 | 5.92 | 55 mins |
| RNN (Multiplicative) | 1.26 | 5.95 | 50 mins |
| Transformer (Base) | 0.92 | 5.09 | 60 mins |
| Transformer (RMSNorm) | 2.89 | 5.09 | 60 mins |
| T5-small (Finetune) | 15.51| 0.92| ~1300s |

## 3. Analysis and Comparison

### Training Efficiency
- **Transformer** exhibits significantly higher training throughput due to its parallelizable self-attention mechanism, completing 5 epochs in ~86s compared to ~180s for **RNN**.

### Performance
- Preliminary results show... (To be completed)

### Ablation Study
- **Attention Mechanism**: ... (To be completed)
- **Normalization/Positional Encoding**: ... (To be completed)

## 4. Visualizations
(Plots of training loss curves will be added here)

## 5. Reflections
(Discussion on trade-offs and personal takeaways)
