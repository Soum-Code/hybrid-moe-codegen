import time
import subprocess

try:
    import winsound
except ImportError:
    pass # Windows specific

kernel = "somnath26/aot-moe-llama3-trainer"

print("========================================")
print("🔍 Autonomous Cloud VRAM Monitor Active")
print("========================================")
print("Pinging Kaggle Cloud API every 5 minutes...")

while True:
    result = subprocess.run(["kaggle", "kernels", "status", kernel], capture_output=True, text=True)
    out = result.stdout.strip()
    
    current_time = time.strftime('%X')
    
    if "KernelWorkerStatus.ERROR" in out:
        print(f"[{current_time}] ❌ FATAL: The cloud instance threw an exception!")
        print("Go to the Kaggle Web GUI to investigate.")
        try:
            winsound.Beep(1000, 1000)
        except: pass
        break
        
    elif "KernelWorkerStatus.COMPLETE" in out:
        print(f"[{current_time}] ✅ SUCCESS!!! The Cloud Execution is officially finished!")
        print("\n📥 Initiating secure transfer protocol to download the AI Weights natively...")
        
        # Automatically pull the output
        subprocess.run(["kaggle", "kernels", "output", kernel])
        
        print("\n📦 Download Complete! The new brain is ready for assimilation!")
        try:
            for _ in range(4):
                winsound.Beep(1500, 300)
                time.sleep(0.1)
        except: pass
        break
        
    elif "KernelWorkerStatus.RUNNING" in out or "KernelWorkerStatus.QUEUED" in out:
        print(f"[{current_time}] ☁️ Remote Status: {out.replace('somnath26/aot-moe-llama3-trainer has status ', '')}")
        # Wait exactly 5 minutes (300 seconds) before pinging again
        time.sleep(300)
    else:
        print(f"[{current_time}] Unknown Output: {out}")
        time.sleep(300)
