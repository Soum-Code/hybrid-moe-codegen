import torch
from torch.utils.data import Dataset, DataLoader
import json
from tokenizer_utils import encode_instruction_code, get_tokenizer


class CodeDataset(Dataset):
    def __init__(self, data_path, max_seq_len=256, split='train', mode='instruction'):
        """
        Args:
            data_path: Path to data directory containing train.json / val.json
            max_seq_len: Maximum sequence length for tokenization
            split: 'train' or 'val'
            mode: 'instruction' (instruction->code) or 'completion' (partial->full code)
        """
        self.data = []
        self.max_seq_len = max_seq_len
        self.mode = mode

        try:
            with open(f"{data_path}/{split}.json", "r", encoding="utf-8") as f:
                self.data = json.load(f)
        except Exception as e:
            print(f"Failed to load data for {split}: {e}. Using dummy data.")
            self.data = [
                {"instruction": "Write a function to return the sum of two numbers.",
                 "code": "def add(a, b):\n    return a + b"}
            ] * 100

        # Initialize tokenizer
        get_tokenizer()

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        item = self.data[idx]
        instruction = item.get("instruction", "")
        code = item.get("code", "")

        # For completion mode, if a 'partial_code' key exists, use it
        if self.mode == "completion" and "partial_code" in item:
            instruction = item["partial_code"]

        encoded = encode_instruction_code(instruction, code, self.max_seq_len, self.mode)
        
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(encoded["labels"], dtype=torch.long),
        }


def get_dataloaders(config):
    train_dataset = CodeDataset(
        config.DATA_PATH, config.MAX_SEQ_LEN, split='train', mode='instruction'
    )
    val_dataset = CodeDataset(
        config.DATA_PATH, config.MAX_SEQ_LEN, split='val', mode='instruction'
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, 
        drop_last=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0
    )
    
    return train_loader, val_loader
