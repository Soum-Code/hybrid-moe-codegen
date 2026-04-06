import json
import random
from datasets import load_dataset
from tqdm import tqdm

def generate_atoms_for_code(code_snippet):
    """
    Synthesize 'Atom of Thoughts' reasoning structures.
    In a true production setting, a larger teacher model (like GPT-4) would generate these.
    Here, we simulate the granular reasoning steps based on code characteristics.
    """
    atoms = []
    
    # Atom 1: Linguistic Analysis
    if "import torch" in code_snippet or "import tensorflow" in code_snippet:
        atoms.append("<atom>Identify domain: Deep Learning / Tensor computations.</atom>")
    elif "def " in code_snippet:
        atoms.append("<atom>Identify domain: Functional definition.</atom>")
    else:
        atoms.append("<atom>Identify domain: Standard imperative scripting.</atom>")
        
    # Atom 2: Structural Planning
    if "for " in code_snippet or "while " in code_snippet:
        atoms.append("<atom>Structural requirement: Implement iterative loop matrix.</atom>")
        atoms.append("<atom>Optimize complexity: Check for potential list comprehensions.</atom>")
        
    if "class " in code_snippet:
        atoms.append("<atom>Architecture: Define Object-Oriented class structure.</atom>")
        
    # Atom 3: Final Execution mapping
    atoms.append("<atom>Synthesize exact syntax mapping.</atom>")
    
    # Combine atoms
    aot_string = "\n".join(atoms) + "\n<execution>\n" + code_snippet + "\n</execution>"
    return aot_string

def build_aot_dataset(num_samples=500):
    print(f"Downloading Codeparrot dataset to build {num_samples} AoT sequences...")
    # Load a small slice of Codeparrot dataset
    dataset = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True)
    
    output_file = "aot_dataset.jsonl"
    
    print(f"Synthesizing Atom of Thoughts into {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        count = 0
        for row in tqdm(dataset):
            code = row["content"]
            
            # Skip massive files
            if len(code) > 2000 or len(code) < 100:
                continue
                
            aot_text = generate_atoms_for_code(code)
            
            # The model learns to predict 'text'
            json.dump({"text": aot_text}, f)
            f.write("\n")
            
            count += 1
            if count >= num_samples:
                break
                
    print("\n✅ AoT Dataset Construction Complete!")
    print("Example Data:")
    print("="*50)
    print(aot_text[:500] + "...\n")

if __name__ == "__main__":
    build_aot_dataset(1000)
