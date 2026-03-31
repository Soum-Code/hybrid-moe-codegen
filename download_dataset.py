import os
import json
import random
from datasets import load_dataset
from config import Config


def prepare_dataset():
    config = Config()
    os.makedirs(config.DATA_PATH, exist_ok=True)
    
    all_train_data = []
    all_val_data = []
    
    for lang in config.LANGUAGES:
        print(f"\n{'='*50}")
        print(f"Downloading HuggingFace 'code_search_net' dataset for: {lang}")
        print(f"{'='*50}")
        
        try:
            dataset = load_dataset(
                "code_search_net", lang, 
                split=f"train[:{config.DATASET_SIZE}]", 
                trust_remote_code=True
            )
            val_dataset = load_dataset(
                "code_search_net", lang, 
                split=f"validation[:{config.VAL_SIZE}]", 
                trust_remote_code=True
            )
        except Exception as e:
            print(f"Failed to download {lang}: {e}")
            continue
        
        def process_data(data_split, lang_name, add_completion=True):
            processed = []
            for item in data_split:
                doc = item.get("func_documentation_string", "")
                code = item.get("func_code_string", "")
                
                if not doc or not code:
                    continue
                    
                # Instruction mode sample
                instruction = doc.strip().split('\n')[0]
                processed.append({
                    "instruction": f"[{lang_name.upper()}] {instruction}",
                    "code": code,
                    "language": lang_name,
                    "mode": "instruction",
                })
                
                # Code completion sample: split at a random point
                if add_completion and len(code) > 50:
                    split_point = random.randint(len(code) // 4, 3 * len(code) // 4)
                    partial = code[:split_point]
                    processed.append({
                        "instruction": f"[{lang_name.upper()}] Complete this code",
                        "code": code,
                        "partial_code": partial,
                        "language": lang_name,
                        "mode": "completion",
                    })
                    
            return processed
        
        print(f"Processing {lang} training data...")
        train_data = process_data(dataset, lang)
        all_train_data.extend(train_data)
        
        print(f"Processing {lang} validation data...")
        val_data = process_data(val_dataset, lang, add_completion=False)
        all_val_data.extend(val_data)
        
        print(f"  {lang}: {len(train_data)} train, {len(val_data)} val samples")
    
    # Shuffle combined data
    random.shuffle(all_train_data)
    random.shuffle(all_val_data)
    
    train_file = os.path.join(config.DATA_PATH, "train.json")
    val_file = os.path.join(config.DATA_PATH, "val.json")
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(all_train_data, f, indent=2)
        
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(all_val_data, f, indent=2)
        
    print(f"\n{'='*50}")
    print(f"Dataset ready!")
    print(f"Languages: {', '.join(config.LANGUAGES)}")
    print(f"Train size: {len(all_train_data)} | Val size: {len(all_val_data)}")
    print(f"Saved to: {train_file} and {val_file}")
    print(f"{'='*50}")


if __name__ == "__main__":
    prepare_dataset()
