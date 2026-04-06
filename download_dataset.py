import os
import json
from datasets import load_dataset
from config import Config

def prepare_dataset():
    config = Config()
    os.makedirs(config.DATA_PATH, exist_ok=True)
    
    print(f"\n{'='*50}")
    print("Downloading real Python samples from HuggingFace CodeParrot...")
    print("This will securely stream the data to avoid downloading the full 50GB.")
    print(f"{'='*50}\n")
    
    # We use streaming=True, meaning it downloads file by file dynamically instead of the whole bulk archive!
    dataset = load_dataset(
        "codeparrot/codeparrot-clean-valid",
        split="train", 
        streaming=True,
        trust_remote_code=True
    )
    
    train_data = []
    val_data = []
    
    # We want exactly 100k training samples, and 2k validation
    target_train_size = 100000
    target_val_size = 2000
    
    count = 0
    print("Streaming and processing python files...")
    for item in dataset:
        code_content = item.get("content", "")
        
        if not code_content or len(code_content) < 50:
            continue
            
        # CodeParrot is purely source code, so we use it for a code completion task
        split_point = len(code_content) // 2
        partial = code_content[:split_point]
        
        sample = {
            "instruction": "[PYTHON] Complete the following Python code:\n" + partial[-100:], 
            "code": code_content,
            "language": "python",
            "mode": "completion",
        }
        
        if count % 10000 == 0 and count > 0:
            print(f"  Processed {count} items...")
            
        if count < target_train_size:
            train_data.append(sample)
        else:
            val_data.append(sample)
            
        count += 1
        if count >= (target_train_size + target_val_size):
            break
    
    train_file = os.path.join(config.DATA_PATH, "train.json")
    val_file = os.path.join(config.DATA_PATH, "val.json")
    
    print("\nSaving large JSON caches locally...")
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2)
        
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2)
        
    print(f"\n{'='*50}")
    print(f"Dataset ready!")
    print(f"Secured a slice of {len(train_data)} train and {len(val_data)} validation samples.")
    print(f"Saved to: {train_file} and {val_file}")
    print(f"{'='*50}")

if __name__ == "__main__":
    prepare_dataset()
