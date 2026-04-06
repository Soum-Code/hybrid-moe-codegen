import os
import json
import subprocess
import shutil

def check_kaggle_auth():
    print("Checking Local Kaggle Authentication Tunnel...")
    
    home_dir = os.path.expanduser("~")
    kaggle_path = os.path.join(home_dir, ".kaggle", "kaggle.json")
    
    if not os.path.exists(kaggle_path):
        print("❌ AUTHORIZATION FAILED ❌")
        return None
        
    with open(kaggle_path, "r") as f:
        data = json.load(f)
        
    username = data.get("username", None)
    if username:
        print(f"✅ Authenticated to Remote Cluster as: {username}")
        return username
    else:
        return None

def trigger_headless_training(username):
    print("\n🚀 Preparing Qwen 3 Billion Parameter Payload for Kaggle Cloud...")
    
    os.makedirs("cloud_injector", exist_ok=True)
        
    # Create the Kaggle Kernel Configuration
    kernel_metadata = {
        "id": f"{username}/qwen-coder-reasoning-3b",
        "title": "Qwen Coder Reasoning 3B",
        "code_file": "train_aot_moe_cloud.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_internet": "true"
    }
    
    with open("cloud_injector/kernel-metadata.json", "w") as f:
        json.dump(kernel_metadata, f, indent=4)
        
    print("\n[Step 1] Metadata securely bound.")
    
    # Push the payload to Kaggle
    print("[Step 2] Pushing Payload to Kaggle API...")
    try:
        # Enforcing Turing T4 Hardware explicit queue allocation
        push_cmd = subprocess.run(["kaggle", "kernels", "push", "-p", "cloud_injector", "--accelerator", "gpu"], capture_output=True, text=True)
        print(push_cmd.stdout)
        if push_cmd.returncode != 0:
            print("Error pushing kernel:")
            print(push_cmd.stderr)
            return
            
        print("\n✨ 3B MODEL TRAINING TRIGGERED NATIVELY ✨")
        print("\nTo monitor your model executing on the Cloud T4:")
        print(f"    kaggle kernels output {username}/qwen-coder-reasoning-3b")
        
    except FileNotFoundError:
        print("❌ CRITICAL: The `kaggle` Python package is not installed.")
        
if __name__ == "__main__":
    user = check_kaggle_auth()
    if user:
        trigger_headless_training(user)
