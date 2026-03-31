import streamlit as st
import requests
import json

# Configure page
st.set_page_config(page_title="AI Code Generator", page_icon="💻", layout="wide")

# Premium Dark Theme Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    
    .stTextArea textarea {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 14px !important;
        border-radius: 12px !important;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    div[data-testid="stTabs"] button {
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>💻 Hybrid MoE Code Generator</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Powered by Sparse Mixture of Experts + Rotary Embeddings + Causal Convolutions</p>", unsafe_allow_html=True)

API_BASE = "http://127.0.0.1:8000"

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    language = st.selectbox("🌐 Language", ["python", "javascript", "go"], index=0)
    strategy = st.selectbox("🎯 Decoding Strategy", ["sample", "greedy", "beam_search"])
    max_tokens = st.slider("📏 Max Tokens", min_value=10, max_value=500, value=100, step=10)
    
    if strategy == "sample":
        temperature = st.slider("🌡️ Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.1)
        top_k = st.slider("🔝 Top-K", min_value=1, max_value=100, value=50, step=5)
    else:
        temperature = 1.0
        top_k = 50
        
    if strategy == "beam_search":
        num_beams = st.slider("🔍 Num Beams", min_value=2, max_value=10, value=3, step=1)
    else:
        num_beams = 3
    
    st.markdown("---")
    st.markdown("### 🔌 API Status")
    try:
        r = requests.get(f"{API_BASE}/health", timeout=2)
        if r.status_code == 200:
            health = r.json()
            st.success(f"Backend running on `{health.get('device', '?')}` ✅")
            st.caption(f"Vocab: {health.get('vocab_size', '?')} | Languages: {', '.join(health.get('languages', []))}")
        else:
            st.warning("Backend error ❌")
    except:
        st.error("Backend offline ❌")
        st.caption("Run: `uvicorn api:app --port 8000`")

# Main Tabs
tab_generate, tab_complete, tab_metrics = st.tabs(["🚀 Generate Code", "✏️ Code Completion", "📊 Metrics"])

# ===== TAB 1: Code Generation =====
with tab_generate:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Enter Instruction")
        instruction = st.text_area(
            "What should the code do?", height=200,
            placeholder=f"Example: Write a {language} function to calculate the Fibonacci sequence.",
            key="instruction_input",
        )
        generate_btn = st.button("🚀 Generate Code", type="primary", use_container_width=True, key="gen_btn")
    
    with col2:
        st.subheader("Generated Output")
        
        if generate_btn and instruction:
            with st.spinner("Generating code via Hybrid MoE Model..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/generate",
                        json={
                            "instruction": instruction,
                            "language": language,
                            "max_tokens": max_tokens,
                            "strategy": strategy,
                            "num_beams": num_beams,
                            "temperature": temperature,
                            "top_k": top_k,
                        },
                        timeout=60,
                    )
                    if response.status_code == 200:
                        result = response.json()
                        lang_map = {"python": "python", "javascript": "javascript", "go": "go"}
                        st.code(result.get("generated_code", ""), language=lang_map.get(language, "python"))
                        st.success(f"Generated using `{result.get('strategy', strategy)}` strategy")
                    else:
                        st.error(f"API Error {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"Failed to connect: {str(e)}")

# ===== TAB 2: Code Completion =====
with tab_complete:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Partial Code")
        partial_code = st.text_area(
            "Enter partial code to complete:", height=250,
            placeholder="def fibonacci(n):\n    if n <= 1:\n        return n\n    ",
            key="partial_input",
        )
        complete_btn = st.button("✏️ Complete Code", type="primary", use_container_width=True, key="comp_btn")
    
    with col2:
        st.subheader("Completed Output")
        
        if complete_btn and partial_code:
            with st.spinner("Completing code..."):
                try:
                    response = requests.post(
                        f"{API_BASE}/complete",
                        json={
                            "partial_code": partial_code,
                            "language": language,
                            "max_tokens": max_tokens,
                            "strategy": "greedy",
                            "temperature": temperature,
                            "top_k": top_k,
                        },
                        timeout=60,
                    )
                    if response.status_code == 200:
                        result = response.json()
                        st.code(result.get("completed_code", ""), language=language)
                        st.success("Code completion done!")
                    else:
                        st.error(f"API Error {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"Failed to connect: {str(e)}")

# ===== TAB 3: Metrics & Training Log =====
with tab_metrics:
    st.subheader("📈 Training History")
    
    try:
        r = requests.get(f"{API_BASE}/training-log", timeout=5)
        if r.status_code == 200:
            log_data = r.json()
            if isinstance(log_data, list) and len(log_data) > 0:
                import pandas as pd
                df = pd.DataFrame(log_data)
                
                # Loss chart
                chart_data = df[["epoch", "train_loss", "val_loss"]].set_index("epoch")
                st.line_chart(chart_data, use_container_width=True)
                
                # Metrics cards
                col1, col2, col3, col4 = st.columns(4)
                latest = log_data[-1]
                col1.metric("Train Loss", f"{latest['train_loss']:.4f}")
                col2.metric("Val Loss", f"{latest['val_loss']:.4f}")
                col3.metric("CE Loss", f"{latest['train_ce_loss']:.4f}")
                col4.metric("Learning Rate", f"{latest['learning_rate']:.6f}")
                
                with st.expander("Full Training Log"):
                    st.dataframe(df, use_container_width=True)
            else:
                st.info("No training data yet. Run `python train.py` first.")
        else:
            st.info("No training data available.")
    except:
        st.warning("Cannot reach API. Start the backend first.")
    
    st.markdown("---")
    st.subheader("🎯 Evaluation Metrics")
    
    try:
        r = requests.get(f"{API_BASE}/evaluate", timeout=5)
        if r.status_code == 200:
            eval_data = r.json()
            if "bleu_score" in eval_data:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("BLEU Score", f"{eval_data['bleu_score']:.4f}")
                col2.metric("Exact Match", f"{eval_data['exact_match']:.4f}")
                col3.metric("Char Error Rate", f"{eval_data['character_error_rate']:.4f}")
                col4.metric("Token F1", f"{eval_data['token_f1']:.4f}")
            else:
                st.info(eval_data.get("message", "Run `python evaluate.py` to generate metrics."))
    except:
        st.info("Run `python evaluate.py` to generate evaluation metrics.")
