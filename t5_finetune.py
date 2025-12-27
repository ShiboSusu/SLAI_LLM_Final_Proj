import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, AdamW
from torch.utils.data import DataLoader
from data_utils import TranslationDataset
import json
from tqdm import tqdm

def finetune_t5(train_path, model_name="google-t5/t5-small", epochs=3, batch_size=8, lr=5e-5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
    
    # Custom dataset wrapper for T5 (T5 needs "translate Chinese to English: " prefix)
    class T5Dataset(torch.utils.data.Dataset):
        def __init__(self, file_path, tokenizer, max_len=128):
            self.data = []
            with open(file_path, 'r') as f:
                for line in f:
                    self.data.append(json.loads(line))
            self.tokenizer = tokenizer
            self.max_len = max_len
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            item = self.data[idx]
            src_text = "translate Chinese to English: " + item['zh']
            tgt_text = item['en']
            
            inputs = self.tokenizer(src_text, max_length=self.max_len, padding='max_length', truncation=True, return_tensors="pt")
            labels = self.tokenizer(tgt_text, max_length=self.max_len, padding='max_length', truncation=True, return_tensors="pt")
            
            return {
                "input_ids": inputs.input_ids.squeeze(),
                "attention_mask": inputs.attention_mask.squeeze(),
                "labels": labels.input_ids.squeeze()
            }

    dataset = T5Dataset(train_path, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = AdamW(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1} Loss: {epoch_loss/len(dataloader)}")
        
    model.save_pretrained("./t5_nmt_model")
    tokenizer.save_pretrained("./t5_nmt_model")

if __name__ == "__main__":
    train_path = "/250010108/nlp/dataset/AP0004_Midterm&Final_translation_dataset_zh_en/train_10k.jsonl"
    # Run fine-tuning for 3 epochs with a small batch size to fit in memory
    finetune_t5(train_path, epochs=3, batch_size=8)
    print("T5 training complete.")
