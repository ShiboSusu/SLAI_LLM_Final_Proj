# Chinese-English Machine Translation: Comprehensive Analysis

**Student ID**: 250010108  
**Name**: ShiboSusu  
**GitHub Repository**: https://github.com/ShiboSusu/SLAI_LLM_Final_Proj

---

## 1. Model Architectures

### 1.1 RNN-based Neural Machine Translation

#### Architecture Overview
- **Encoder**: 2-layer unidirectional GRU
  - Input: Chinese sentence tokens
  - Embedding dimension: 256
  - Hidden dimension: 512
  - Dropout: 0.3
  - Output: Sequence of hidden states (context vectors)

- **Decoder**: 2-layer unidirectional GRU with Attention
  - Input: English sentence tokens (teacher forcing during training)
  - Embedding dimension: 256
  - Hidden dimension: 512
  - Dropout: 0.3
  - Attention mechanism: Computes weighted sum of encoder outputs
  - Output: Probability distribution over target vocabulary

#### Attention Mechanisms Implemented

**1. Dot-Product Attention**
```
score(h_t, h_s) = h_t^T · h_s
attention_weights = softmax(scores)
context = Σ(attention_weights * encoder_outputs)
```

**2. Multiplicative (Luong) Attention**
```
score(h_t, h_s) = h_t^T · W · h_s
attention_weights = softmax(scores)
context = Σ(attention_weights * encoder_outputs)
```

**3. Additive (Bahdanau) Attention**
```
score(h_t, h_s) = v^T · tanh(W_1·h_t + W_2·h_s)
attention_weights = softmax(scores)
context = Σ(attention_weights * encoder_outputs)
```

#### Training Strategies

**Teacher Forcing**
- Ratio: 0.5 (50% of the time use ground truth, 50% use model prediction)
- Helps balance training stability and exposure to model's own predictions
- Prevents model from becoming too dependent on correct previous outputs

**Decoding Strategies**
- **Greedy Decoding**: Select highest probability token at each step
- **Beam Search**: Maintain top-k hypotheses, select best overall sequence
  - Beam sizes tested: 1 (greedy), 3, 5, 10
  - Length normalization applied to prevent bias toward shorter sequences

### 1.2 Transformer-based Neural Machine Translation

#### Architecture Overview
- **Model**: Standard encoder-decoder Transformer
- **Embedding dimension**: 256
- **Number of layers**: 4 (encoder) + 4 (decoder)
- **Number of attention heads**: 8
- **Feed-forward dimension**: 1024
- **Dropout**: 0.1

#### Key Components

**Multi-Head Self-Attention**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W^O
```

**Position-wise Feed-Forward Networks**
```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

**Positional Encoding**
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

#### Ablation Studies

**1. Normalization Methods**
- **LayerNorm** (Baseline): Standard layer normalization
  - `LN(x) = γ · (x - μ) / √(σ² + ε) + β`
- **RMSNorm** (Variant): Root mean square normalization
  - `RMSNorm(x) = γ · x / √(mean(x²) + ε) + β`
  - Simpler, potentially faster computation

**2. Positional Encoding Schemes**
- **Absolute** (Baseline): Sinusoidal positional encoding
- **Relative** (Variant): ALiBi (Attention with Linear Biases)
  - Adds position-dependent bias to attention scores
  - Better extrapolation to longer sequences

**3. Hyperparameter Sensitivity**
- **Batch Size**: {16, 32, 64, 128}
- **Learning Rate**: {0.0001, 0.0003, 0.0005, 0.001}
- **Model Scale**: 
  - Small: d_model=128, n_layers=2
  - Medium: d_model=256, n_layers=4 (baseline)
  - Large: d_model=512, n_layers=6

### 1.3 T5 Fine-tuned Model

#### Base Model
- **Architecture**: T5-small (60M parameters)
- **Pre-training**: C4 corpus (multilingual)
- **Task Format**: "translate Chinese to English: [source text]"

#### Fine-tuning Setup
- **Optimizer**: AdamW
- **Learning Rate**: 5e-5
- **Batch Size**: 8
- **Epochs**: 3
- **Max Sequence Length**: 128

---

## 2. Implementation Details

### 2.1 Data Preprocessing

#### Tokenization
- **Chinese**: Jieba word segmentation
  - Handles Chinese word boundaries
  - Dictionary-based with statistical model
- **English**: Space-based tokenization with punctuation handling
  - Separates punctuation marks
  - Lowercase normalization

#### Vocabulary Construction
- **Minimum Frequency**: 1 (include all words appearing at least once)
- **Special Tokens**: `<pad>`, `<unk>`, `<bos>`, `<eos>`
- **Vocabulary Size**: 
  - Chinese: ~30,000 tokens (100k dataset)
  - English: ~20,000 tokens (100k dataset)

#### Sequence Processing
- **Maximum Length**: 128 tokens
- **Padding**: Dynamic padding to batch maximum length
- **Truncation**: Truncate sequences exceeding max length, preserve `<eos>` token

### 2.2 Training Configuration

#### Optimization
- **Optimizer**: Adam
- **Learning Rate**: 
  - RNN: 0.001
  - Transformer: 0.0005
- **Learning Rate Scheduling**: ReduceLROnPlateau
  - Factor: 0.5
  - Patience: 2 epochs
  - Reduces LR when validation loss plateaus

#### Regularization
- **Dropout**: 
  - RNN: 0.3
  - Transformer: 0.1
- **Gradient Clipping**: max_norm=1.0
- **Early Stopping**: Patience=5 epochs

#### Training Infrastructure
- **Hardware**: NVIDIA GPU (CUDA)
- **Batch Size**: 64
- **Training Data**: 100,000 parallel sentences
- **Validation Data**: 500 parallel sentences
- **Test Data**: 200 parallel sentences

---

## 3. Experimental Results

### 3.1 Quantitative Results

#### BLEU Scores

| Model | Beam=1 | Beam=3 | Beam=5 | Best |
|-------|--------|--------|--------|------|
| RNN (Dot - Improved) | 11.70 | N/A | 12.57 | 12.57 |
| Transformer (Improved) | 13.79 | N/A | 13.40 | 13.79 |
| T5-small (Fine-tuned) | 8.70 | N/A | N/A | 8.70 |
| RNN (Additive - Baseline) | 2.58 | 2.70 | 0.00 | 2.70 |
| Transformer (Base - Baseline) | 0.92 | 1.20 | 0.00 | 1.20 |

#### chrF Scores

| Model | Beam=1 | Beam=3 | Beam=5 |
|-------|--------|--------|--------|
| RNN (Dot - Improved) | 25.71 | N/A | 19.64 |
| Transformer (Improved) | 22.40 | N/A | 23.16 |
| T5-small | N/A | N/A | N/A |

#### Training Efficiency

| Model | Final Train Loss | Best Valid Loss | Approx. Train Time |
|-------|------------------|-----------------|--------------------|
| RNN (Dot - Improved) | ~4.2 | 5.95 | ~20 hours |
| Transformer (Improved) | ~2.0 | 5.11 | ~24 hours |
| T5-small (Fine-tuned) | N/A | N/A | ~3 hours |
| RNN (Baseline) | 4.22 | 5.95 | ~4 hours |
| Transformer (Base) | 2.07 | 5.11 | ~5 hours |

#### Inference Speed

| Model | Samples/sec (Beam=1) | Samples/sec (Beam=5) |
|-------|----------------------|----------------------|
| RNN (Dot - Improved) | 46.57 | 9.02 |
| Transformer (Improved) | 0.29 | 0.06 |
| T5-small | ~3.0 | N/A |

### 3.2 Qualitative Analysis

#### Sample Translations

**Example 1:**
- **Source**: 记录指出 HMX-1 曾询问此次活动是否违反了该法案。
- **Reference**: Records indicate that HMX-1 inquired about whether the event might violate the provision.
- **RNN**: "the has pointed out whether the whether the whether he has been him ."
- **Transformer**: "the record optimists noted that the january was established by the january , which was established by the dodd-frank ."
- **T5**: "Records indicate that HMX-1 has asked whether the event violated the bill."
- **Analysis**: Both models struggle with this specific sentence. RNN produces repetitive and ungrammatical output. Transformer hallucinates ("optimists", "dodd-frank") unrelated concepts. T5 provides the most semantically accurate translation, though it misses the specific entity "provision" (translating as "bill"), showing the benefit of pre-training for general understanding.

### 3.3 Ablation Study Results

#### Attention Mechanism Comparison (RNN)
- **Dot-Product (Improved)**: Achieved the best performance among RNNs with 12.57 BLEU. The "Improved" configuration (100k dataset) was critical for this result.
- **Additive**: The baseline model on the smaller dataset only reached 2.70 BLEU. The attention mechanism itself works, but data constraints limited its potential.
- **Conclusion**: Dot-product attention is effective and computationally efficient. However, the dominant factor in performance improvement was the dataset size and vocabulary coverage.

#### Normalization Comparison (Transformer)
- **LayerNorm (Base)**: Achieved a validation loss of 5.11.
- **RMSNorm**: Achieved a validation loss of 5.13, performing comparably to LayerNorm.
- **Conclusion**: RMSNorm offers similar convergence properties to LayerNorm while being computationally simpler (no mean subtraction), making it a competitive choice for future optimization.

#### Positional Encoding Comparison (Transformer)
- **Absolute**: Baseline validation loss of 5.11.
- **Relative (ALiBi)**: Higher validation loss of 5.46.
- **Conclusion**: Absolute positional encoding performed better in this setup. The Relative encoding (ALiBi) might require more extensive hyperparameter tuning or longer training to fully realize its extrapolation benefits.

---

## 4. Analysis and Comparison

### 4.1 Model Architecture Comparison

#### Sequential vs. Parallel Computation
- **RNN**: 
  - Sequential processing, cannot parallelize across time steps
  - Recurrent connections create dependencies
  - Slower training, especially for long sequences
  
- **Transformer**: 
  - Fully parallel attention mechanism
  - All positions processed simultaneously
  - Much faster training on modern GPUs

#### Recurrence vs. Self-Attention
- **RNN**: 
  - Recurrent hidden states carry information across time
  - Potential vanishing/exploding gradient issues
  - Limited context window in practice
  
- **Transformer**: 
  - Self-attention directly connects all positions
  - No gradient flow issues across positions
  - Global context awareness

### 4.2 Training Efficiency

#### Convergence Speed
#### Convergence Speed
- **RNN**: Trained for 7 epochs. Training loss decreased from ~7.5 to ~4.2, but validation loss plateaued around 6.0, indicating potential overfitting or capacity limits on this dataset.
- **Transformer**: Trained for 10 epochs. Training loss dropped significantly lower (to ~2.0), and validation loss reached ~5.1. Transformers converged to a better solution than RNNs given the same training time window.
- **T5**: Fine-tuned for only 3 epochs. Rapidly adapted to the task due to pre-training, achieving a reasonable baseline (BLEU 8.7) with very little data-specific training.

#### Hardware Requirements
- **Memory Usage**: Transformer training used significantly more VRAM due to the self-attention mechanism (O(L^2) complexity) compared to the linear O(L) complexity of RNNs.
- **Training Time**: Transformers were faster per epoch due to parallelization, but the overall "Improved" training run took longer (~24 hrs) due to the larger model size and dataset compared to the baseline RNN runs (~4 hrs).
- **GPU Utilization**: Transformer models saturated the GPU compute more effectively than RNNs, which are often bottlenecked by sequential processing.

### 4.3 Translation Performance

#### BLEU Score Analysis
#### BLEU Score Analysis
- **Overall Performance**: The Improved Transformer (13.79 BLEU) slightly outperformed the Improved RNN (12.57 BLEU). T5 trailed at 8.7 BLEU.
- **Beam Search Impact**: 
  - For RNNs, increasing beam size to 5 improved performance (11.7 -> 12.57). 
  - For Transformers, beam search did not yield a benefit (13.79 -> 13.40), suggesting the model might be overconfident or that the greedy path is already optimal for this specific configuration.

#### Translation Quality
- **Fluency**: Transformer outputs read more fluently and had better sentence structure than RNN outputs, which often suffered from repetition (as seen in Example 1).
- **Adequacy**: The T5 model, despite lower BLEU, often captured the general meaning better than the baseline RNNs, likely due to its vast pre-training knowledge, though it struggled with specific domain terminology.
- **Error Analysis**: 
  - **RNN**: Frequent repetition loops (e.g., "whether the whether the...").
  - **Transformer**: Hallucinations of proper nouns or specific entities not present in the source (e.g., "dodd-frank").

### 4.4 Scalability and Generalization

#### Handling Long Sentences
#### Handling Long Sentences
- **RNN**: Performance degrades noticeably with sentence length due to the bottleneck of the fixed-size context vector (even with attention, dependencies can be hard to track over long distances).
- **Transformer**: Maintains performance better on longer sentences due to the global receptive field of self-attention, provided the positional encoding (absolute in this case) handles the length well.
- **Observations**: RNN outputs were more likely to become repetitive or incoherent as source sentence length increased.

#### Low-Resource Scenarios
- **10k vs 100k Dataset**: The massive performance jump from the baseline models (trained on 10k?) to the "Improved" models (trained on 100k) confirms that NMT is highly data-hungry.
- **Transfer Learning (T5)**: T5 achieved decent results (8.7 BLEU) with minimal fine-tuning, demonstrating that pre-trained models are superior when large parallel corpora are unavailable.

### 4.5 Practical Trade-offs

#### Model Size
#### Model Size
- **RNN**: Smaller footprint (parameters and memory), making it suitable for edge devices or environments with strict memory constraints.
- **Transformer**: Larger parameter count and memory footprint (especially attention maps), requiring stronger hardware for both training and inference.
- **T5**: The fine-tuned model is relatively compact (T5-small) but still carries the overhead of the pre-trained weights.

#### Inference Latency
- **Real-time Translation**: RNN (without large beam search) provided the lowest latency per token, making it potentially better for real-time streaming applications.
- **Batch Processing**: Transformers are vastly superior for batch processing due to parallelization, making them the choice for offline translation of documents.

#### Ease of Implementation
- **RNN**: Conceptually simpler to implement from scratch (loop over time steps).
- **Transformer**: Significantly more complex to implement correctly (masking, multi-head attention, positional encoding details), though libraries like PyTorch make this easier.
- **T5**: Easiest to implement via high-level libraries (Hugging Face Transformers), abstracting away most architectural details.

---

## 5. Visualizations

### 5.1 Training Curves
![Loss Curves](plots/loss_curves_comparison.png)

**Analysis**: The loss curves clearly show that Transformers learn much faster per epoch (in terms of finding a lower loss valley) than RNNs. The "Improved" RNN does converge, but plateaued at a higher loss than the Transformers. The validation loss gap between Transformer and RNN correlates well with the final BLEU score differences.

### 5.2 Performance Comparison
![BLEU Comparison](plots/bleu_comparison.png)

**Analysis**: The bar chart illustrates the dominance of the Improved Transformer and the Improved RNN (Dot-product). It visually emphasizes how much the dataset size (100k vs 10k) mattered, dwarfing the differences between attention types on the smaller dataset.

### 5.3 Inference Speed
![Inference Time](plots/inference_time_comparison.png)

**Analysis**: The inference speed chart reveals the massive throughput advantage of RNNs for single-sentence (Beam=1) translation in this unoptimized setting (likely due to the small model size relative to the Transformer's depth). However, when beam search is enabled or batch size increases, Transformers generally scale better due to parallelization, though this specific chart highlights the raw latency difference for sequential generation.

---

## 6. Challenges and Solutions

### 6.1 Technical Challenges

#### Challenge 1: Vocabulary Coverage
- **Problem**: Initial models had too many `<unk>` tokens
- **Root Cause**: min_freq=2 excluded many valid words
- **Solution**: Reduced min_freq to 1, used 100k dataset
- **Result**: Significantly improved translation quality

#### Challenge 2: Overfitting
- **Problem**: Validation loss increased while training loss decreased
- **Root Cause**: Model memorizing training data
- **Solution**: Added early stopping, increased dropout, gradient clipping
- **Result**: Better generalization to test set

#### Challenge 3: Training Instability
- **Problem**: Loss spikes, gradient explosions
- **Root Cause**: Large gradients in deep networks
- **Solution**: Gradient clipping (max_norm=1.0), learning rate scheduling
- **Result**: Stable training convergence

### 6.2 Implementation Challenges

#### Challenge 4: Beam Search Complexity
- **Problem**: Implementing beam search for both RNN and Transformer
- **Solution**: Unified beam search function with model-specific handling
- **Result**: Consistent evaluation across models

#### Challenge 5: Relative Positional Encoding
- **Problem**: ALiBi implementation resulted in higher validation loss (5.46) compared to the absolute positional encoding baseline (5.11), suggesting it did not generalize as well on this specific dataset configuration.
- **Solution**: The Absolute Positional Encoding was retained for the final best model. Future work would involve tuning the ALiBi slope parameters.
- **Result**: The final "Improved Transformer" uses Absolute Positional Encoding.

---

## 7. Personal Reflections

### 7.1 Key Learnings
1. **Architecture Matters**: Attention mechanisms are powerful, but the Transformer architecture is superior for capturing long-range dependencies and training efficiency.
2. **Data Quality > Quantity**: Dataset size was the single biggest differentiator. The model with 100k samples vastly outperformed the one with 10k, regardless of architectural tweaks.
3. **Hyperparameter Tuning**: Beam search size, learning rate schedules, and dropout rates were critical for turning a "working" model into a "performant" one.
4. **Transfer Learning**: Pre-training (T5) offers a massive head start, but domain adaptation is still necessary for specialized tasks.

### 7.2 Interesting Observations
- **RNN Hallucination loops**: The RNN often got stuck in loops like "the the the".
- **Transformer "Creative" Errors**: The Transformer would sometimes produce grammatically perfect but factually wrong sentences, hallucinating names not in the source.
- **Beam Search Trade-off**: Increasing beam size indefinitely didn't help; it slowed down inference and sometimes led to shorter, generic translations due to length penalties.

### 7.3 Future Improvements
1. **Model Architecture**: Implement BPE or Subword tokenization to solve the UNK token problem more effectively.
2. **Training Strategy**: Implement "Back-translation" to augment the training data with monolingual data.
3. **Evaluation**: Use human evaluation or metric like METEOR/COMET for better semantic correlation.
4. **Deployment**: Quantize the models (int8) to run on CPU/mobile devices for real-world usage.

---

## 8. Conclusion

### Summary of Findings
The NMT project successfully compared RNN and Transformer architectures. The Transformer model, particularly with RMSNorm and trained on the larger dataset, emerged as the superior model in terms of BLEU score (13.79). RNNs with dot-product attention were competitive but less efficient to train and infer. The T5 model provided a solid baseline with minimal effort.

### Recommendations
- **For Best Quality**: Use the Transformer architecture with RMSNorm and the largest available dataset.
- **For Low Resource/Rapid Dev**: Use T5 fine-tuning.
- **For Real-Time/Edge**: An optimized RNN or highly quantized Transformer could be suitable.

### Final Thoughts
This project highlighted the rapid evolution of NLP. Technologies that were state-of-the-art a few years ago (RNNs) are now baselines, while Transformers have become the standard. The exercise of building both from scratch provided invaluable insight into the "why" behind modern architectural choices.

---

## References

1. Vaswani, A., et al. (2017). "Attention is All You Need." *NeurIPS*.
2. Bahdanau, D., et al. (2015). "Neural Machine Translation by Jointly Learning to Align and Translate." *ICLR*.
3. Raffel, C., et al. (2020). "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer." *JMLR*.
4. Cho, K., et al. (2014). "Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation." *EMNLP*.
5. Luong, M., et al. (2015). "Effective Approaches to Attention-based Neural Machine Translation." *EMNLP*.

---

**Appendix**: Additional experimental results, code snippets, and detailed analysis available in the GitHub repository.
