import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
import json
from tqdm import tqdm
import sacrebleu
import argparse

def evaluate_t5(model_path, test_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path).to(device)
    
    with open(test_path, 'r') as f:
        test_data = [json.loads(line) for line in f]
    
    translations = []
    references = []
    
    model.eval()
    for item in tqdm(test_data, desc="Evaluating T5"):
        src_text = "translate Chinese to English: " + item['zh']
        tgt_text = item['en']
        
        inputs = tokenizer(src_text, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(inputs.input_ids, max_length=128)
        
        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        translations.append(translation)
        references.append([tgt_text])
        
    bleu = sacrebleu.corpus_bleu(translations, references)
    print(f"BLEU score: {bleu.score}")
    
    # Save results to JSON
    results = {
        "beam_1": {
            "bleu": bleu.score,
            "chrf": 0.0, # Placeholder
            "inference_time": 0.0, # Placeholder
            "samples_per_second": 0.0 # Placeholder
        }
    }
    with open("t5_evaluation_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    return bleu.score

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default="./t5_nmt_model")
    parser.add_argument('--test_path', type=str, required=True)
    args = parser.parse_args()
    
    evaluate_t5(args.model_path, args.test_path)
