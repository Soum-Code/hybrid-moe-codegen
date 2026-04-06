import streamlit as st
import requests
import json
import pandas as pd
import time

# Configure page
st.set_page_config(page_title="Hybrid MoE Engine", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

# --- UI Theme Control ---
with st.sidebar:
    st.header("🎨 Appearance & Theming")
    theme_mode = st.radio("Mode", ["Dark 🌙", "Light ☀️"], horizontal=True)
    accent_color = st.selectbox("Accent Color", ["Cyber Purple", "Neon Blue", "Emerald Green", "Sunset Orange", "Hot Pink"])
    st.markdown("---")

# Theme definitions
if "Dark" in theme_mode:
    bg_color = "#0B0F19"
    card_bg = "rgba(20, 26, 41, 0.7)"
    text_color = "#E2E8F0"
    text_muted = "#94A3B8"
    border_color = "rgba(255, 255, 255, 0.1)"
    code_bg = "rgba(0, 0, 0, 0.3)"
else:
    bg_color = "#F8FAFC"
    card_bg = "rgba(255, 255, 255, 0.8)"
    text_color = "#1E293B"
    text_muted = "#64748B"
    border_color = "rgba(0, 0, 0, 0.1)"
    code_bg = "rgba(0, 0, 0, 0.03)"

# Accent definitions
accent_map = {
    "Cyber Purple": ("#8B5CF6", "#C084FC", "linear-gradient(135deg, #667eea 0%, #764ba2 100%)", "0px 0px 15px rgba(139, 92, 246, 0.5)"),
    "Neon Blue": ("#3B82F6", "#60A5FA", "linear-gradient(135deg, #00c6ff 0%, #0072ff 100%)", "0px 0px 15px rgba(59, 130, 246, 0.5)"),
    "Emerald Green": ("#10B981", "#34D399", "linear-gradient(135deg, #11998e 0%, #38ef7d 100%)", "0px 0px 15px rgba(16, 185, 129, 0.5)"),
    "Sunset Orange": ("#F97316", "#FDBA74", "linear-gradient(135deg, #ff4e50 0%, #f9d423 100%)", "0px 0px 15px rgba(249, 115, 22, 0.5)"),
    "Hot Pink": ("#EC4899", "#F472B6", "linear-gradient(135deg, #f857a6 0%, #ff5858 100%)", "0px 0px 15px rgba(236, 72, 153, 0.5)")
}
acc_primary, acc_light, acc_gradient, acc_glow = accent_map[accent_color]

# Premium CSS Injection
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Fira+Code:wght@400;500&display=swap');
    
    /* Background & Global Styles */
    .stApp {{
        background: radial-gradient(circle at top right, #1e1b4b 0%, #0f172a 35%, #020617 100%);
        font-family: 'Outfit', sans-serif;
        color: #f1f5f9;
    }}
    
    /* Neural Animations */
    @keyframes neuralPulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(139, 92, 246, 0.4); transform: scale(1); }}
        70% {{ box-shadow: 0 0 0 15px rgba(139, 92, 246, 0); transform: scale(1.02); }}
        100% {{ box-shadow: 0 0 0 0 rgba(139, 92, 246, 0); transform: scale(1); }}
    }}
    
    @keyframes atomFade {{
        from {{ opacity: 0; transform: translateY(10px); filter: blur(4px); }}
        to {{ opacity: 1; transform: translateY(0); filter: blur(0); }}
    }}
    
    /* Typography & Headers */
    .main-header {{
        background: linear-gradient(to right, #f1f5f9, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0px;
        letter-spacing: -2px;
    }}
    
    .sub-header {{
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 400;
        margin-bottom: 2rem;
        letter-spacing: 1px;
        text-transform: uppercase;
    }}
    
    /* Premium Neural Cards */
    .glass-card {{
        background: rgba(15, 23, 42, 0.6);
        backdrop-filter: blur(24px) saturate(180%);
        -webkit-backdrop-filter: blur(24px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 10px 32px 0 rgba(0, 0, 0, 0.4);
        transition: all 0.4s cubic-bezier(0.16, 1, 0.3, 1);
    }}
    .glass-card:hover {{
        border-color: rgba(139, 92, 246, 0.3);
        transform: translateY(-4px);
        box-shadow: 0 20px 48px 0 rgba(0, 0, 0, 0.6);
    }}
    
    /* Reason Card (Atoms) */
    .atom-card {{
        background: rgba(139, 92, 246, 0.05);
        border-left: 3px solid #8b5cf6;
        padding: 1rem;
        border-radius: 0 12px 12px 0;
        margin: 10px 0;
        animation: atomFade 0.6s ease-out forwards;
        font-size: 0.95rem;
        color: #e2e8f0;
    }}
    
    /* Metrics Highlighting */
    .metric-container {{
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }}
    
    .metric-value {{
        font-family: 'Fira Code', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #8b5cf6;
    }}
    
    /* Button Aesthetics */
    .stButton>button {{
        width: 100%;
        border-radius: 12px !important;
        padding: 0.8rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
        border: none !important;
        color: white !important;
        transition: all 0.3s ease !important;
        text-transform: uppercase;
        letter-spacing: 1px;
    }}
    .stButton>button:hover {{
        box-shadow: 0 0 20px rgba(168, 85, 247, 0.4) !important;
        transform: scale(1.02);
    }}
    
    /* Inputs */
    .stTextArea textarea {{
        background: rgba(2, 6, 23, 0.4) !important;
        border-radius: 15px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        font-family: 'Fira Code', monospace !important;
        color: #f1f5f9 !important;
    }}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>⚡ NEURAL ENGINE 3B</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Hyper-Scale MoE Reasoning Platform</p>", unsafe_allow_html=True)

from config import API_BASE

# Sidebar Technical Settings
with st.sidebar:
    st.header("⚙️ Inference Config")
    
    language = st.selectbox("🌐 Output Language", ["python", "javascript", "go"], index=0)
    strategy = st.selectbox("🎯 Decoding Strategy", ["sample", "greedy", "beam_search"])
    max_tokens = st.slider("📏 Max Sequence Length", min_value=10, max_value=500, value=150, step=10)
    
    if strategy == "sample":
        temperature = st.slider("🌡️ Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.1)
        top_k = st.slider("🔝 Top-K", min_value=1, max_value=100, value=50, step=5)
    else:
        temperature = 1.0
        top_k = 50
        
    if strategy == "beam_search":
        num_beams = st.slider("🔍 Number of Beams", min_value=2, max_value=10, value=3, step=1)
    else:
        num_beams = 3
    
    st.markdown("---")
    st.markdown("### 🔌 Server Status")
    try:
        r = requests.get(f"{API_BASE}/health", timeout=2)
        if r.status_code == 200:
            health = r.json()
            st.success(f"Backend Node Online ✅")
            st.caption(f"Compute Engine: `{health.get('device', '?')}`")
            st.caption(f"Architecture: 3-Billion Parameters")
        else:
            st.warning("Backend Error ❌")
    except:
        st.error("Engine Offline ❌")
        st.caption("Please start the API backend.")

# Main Tabs
tab_generate, tab_metrics = st.tabs(["🚀 Neural Generation", "📊 Training Telemetry"])

# ===== TAB 1: Code Generation =====
with tab_generate:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Input Directive")
        instruction = st.text_area(
            "Enter the natural language prompt:", height=100,
            placeholder=f"Example: Write an elegant {language} function to calculate the Fibonacci sequence optimally.",
            key="instruction_input",
            label_visibility="collapsed"
        )
        generate_btn = st.button("🚀 Invoke Model Inference", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Generated Source")
        
        if "active_atoms" not in st.session_state:
            st.session_state.active_atoms = []
        if "active_code" not in st.session_state:
            st.session_state.active_code = ""
        if "sandboxed_output" not in st.session_state:
            st.session_state.sandboxed_output = ""
        if "sandbox_status" not in st.session_state:
            st.session_state.sandbox_status = None
        if "active_code_fixed" not in st.session_state:
            st.session_state.active_code_fixed = ""
            
        if generate_btn and instruction:
            with st.spinner("Initializing MoE Transformer Layers..."):
                time.sleep(0.5) # Feel-good UI delay
                try:
                    with requests.post(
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
                        stream=True,
                        timeout=300,
                    ) as response:
                        if response.status_code == 200:
                            reasoning_placeholder = st.empty()
                            code_placeholder = st.empty()
                            
                            full_stream = ""
                            st.session_state.active_atoms = []
                            st.session_state.active_code = ""
                            
                            for chunk in response.iter_content(chunk_size=None):
                                if chunk:
                                    text = chunk.decode("utf-8")
                                    full_stream += text
                                    
                                    # Parse AoT Tags Live
                                    temp_atoms = []
                                    import re
                                    atom_matches = re.findall(r'<atom>(.*?)</atom>', full_stream, re.DOTALL)
                                    execution_match = re.search(r'<execution>(.*)', full_stream, re.DOTALL)
                                    
                                    # Update UI
                                    if atom_matches:
                                        with reasoning_placeholder.container():
                                            st.markdown("#### 🧠 Neural Synthesis")
                                            for atom in atom_matches:
                                                st.markdown(f"<div class='atom-card'>✨ {atom}</div>", unsafe_allow_html=True)
                                    
                                    if execution_match:
                                        code_content = execution_match.group(1).replace("</execution>", "").strip()
                                        st.session_state.active_code = code_content
                                        lang_map = {"python": "python", "javascript": "javascript", "go": "go"}
                                        code_placeholder.code(code_content, language=lang_map.get(language, "python"))
                                        
                            st.session_state.active_atoms = atom_matches
                            st.session_state.sandbox_status = None
                            st.session_state.active_code_fixed = ""
                        else:
                            st.error(f"API Error {response.status_code}: {response.text}")
                except Exception as e:
                    st.error(f"Inference Engine Unreachable: {repr(e)}")
                    
        # The code is already displayed via code_placeholder during streaming.
        # We only need the validation logic here.
        if st.session_state.active_code:
            st.markdown("---")
            st.subheader("💻 Validation Sandbox")
            
            if st.button("🔨 Execute Code in Secure Sandbox"):
                with st.spinner("Running isolated subprocess..."):
                    try:
                        # Clean code for the sandbox (ensure no XML residues)
                        clean_code = st.session_state.active_code
                        clean_code = re.sub(r'<.*?>', '', clean_code) 
                        
                        res = requests.post(f"{API_BASE}/execute", json={"code": clean_code}, timeout=10)
                        if res.status_code == 200:
                            data = res.json()
                            st.session_state.sandboxed_output = data["output"]
                            st.session_state.sandbox_status = data["status"]
                            
                            # THE AUTO-HEALER REFLEX
                            if data["status"] == "error":
                                st.warning("Syntax Error Caught. Initiating Neural Auto-Healer...")
                                fix_prompt = f"Fix this broken programming logic. It crashed with this Traceback Error:\n{data['output']}\n\nBROKEN CODE TO FIX:\n{st.session_state.active_code}"
                                heal_res = requests.post(f"{API_BASE}/generate", json={"instruction": fix_prompt, "language": language, "max_tokens": max_tokens + 50, "strategy": "greedy"}, timeout=300)
                                if heal_res.status_code == 200:
                                    st.session_state.active_code_fixed = heal_res.json().get("generated_code", "")
                    except Exception as e:
                        st.error(f"Sandbox disconnected: {e}")
            
            if st.session_state.sandbox_status == "success":
                st.success("Execution Successful!")
                with st.expander("View Terminal Output", expanded=False):
                    st.code(st.session_state.sandboxed_output, language="shell")
            elif st.session_state.sandbox_status == "error":
                st.error("Execution Failed! Standard Error Caught:")
                with st.expander("View Error Traceback", expanded=False):
                    st.code(st.session_state.sandboxed_output, language="shell")
                
                if st.session_state.active_code_fixed:
                    st.markdown("##### ✨ Auto-Healed Version")
                    st.code(st.session_state.active_code_fixed, language=lang_map.get(language, "python"))
                    
        elif not generate_btn:
            st.info("Awaiting structural directive. Click the invoke button to stream code from the Neural Engine.")
            
        st.markdown("</div>", unsafe_allow_html=True)

# ===== TAB 2: Metrics & Training Log =====
with tab_metrics:
    st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("📈 Model Training Telemetry")
    
    try:
        r = requests.get(f"{API_BASE}/training-log", timeout=5)
        if r.status_code == 200:
            log_data = r.json()
            if isinstance(log_data, list) and len(log_data) > 0:
                df = pd.DataFrame(log_data)
                
                # Metrics cards
                col1, col2, col3, col4 = st.columns(4)
                latest = log_data[-1]
                col1.metric("Final Train Loss", f"{latest.get('loss', 0.0):.4f}" if 'loss' in latest else "---")
                col2.metric("Backbone", "3B (Qwen 2.5)")
                col3.metric("Quantization", "4-Bit nf4")
                col4.metric("Parameters", "3.0B")
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # Loss chart
                st.markdown("##### Loss Convergence Over Epoches")
                chart_data = df[["epoch", "train_loss", "val_loss"]].set_index("epoch")
                st.line_chart(chart_data, use_container_width=True, color=[acc_primary, "#E2E8F0"])
                
            else:
                st.info("No training telemetry found.")
    except:
        st.warning("Cannot reach API. Start the backend first.")
    
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("🎯 Final Mathematical Evaluation Benchmarks")
    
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
                st.info(eval_data.get("message", "Click below to calculate evaluation metrics."))
    except:
        st.info("Evaluation data not ready.")
        
    st.markdown("</div>", unsafe_allow_html=True)
