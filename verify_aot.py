import requests
import json

def test_aot_engine():
    url = "http://localhost:8000/generate"
    # Simple prompt to trigger reasoning
    payload = {
        "instruction": "Write a function to calculate circle area in python",
        "max_tokens": 200,
        "strategy": "greedy"
    }
    
    print(f"🚀 Dispatching 'Atom of Thoughts' Verification Request to {url}...")
    try:
        # Use stream=False to get the final result easily
        response = requests.post(url, json=payload, timeout=60)
        
        if response.status_code == 200:
            output = response.text
            print("\n" + "="*50)
            print("🧠 RAW ATOMIC REASONING OUTPUT:")
            print("="*50)
            print(output)
            print("="*50)
            
            if "<atom>" in output and "<execution>" in output:
                print("\n✅ VERIFICATION SUCCESS: AoT Tags are fully functional!")
            else:
                print("\n⚠️ WARNING: AoT Tags missing from output. Check alignment.")
        else:
            print(f"❌ API ERROR {response.status_code}: {response.text}")
            
    except Exception as e:
        print(f"❌ TEST FAILED: {e}")

if __name__ == "__main__":
    test_aot_engine()
