import streamlit as st
import os
import json
import time
import torch
import numpy as np
import pandas as pd
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import PeftModel
import tempfile
import pickle
import gdown

# Set page configuration
st.set_page_config(
    page_title="MEDIGUIDE - Medical Question Answering",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #666;
    text-align: center;
    margin-bottom: 3rem;
}
.model-card {
    border: 2px solid #e6e6e6;
    border-radius: 10px;
    padding: 1rem;
    margin: 1rem 0;
    background-color: #f8f9fa;
}
.model-selected {
    border-color: #1f77b4;
    background-color: #e6f3ff;
}
.generation-output {
    background-color: #f5f5f5;
    padding: 1rem;
    border-radius: 8px;
    border-left: 4px solid #1f77b4;
    margin: 1rem 0;
}
.warning-box {
    background-color: #fff3cd;
    border: 1px solid #ffeaa7;
    border-radius: 8px;
    padding: 1rem;
    margin: 1rem 0;
    border-left: 4px solid #f39c12;
}
.error-box {
    background-color: #f8d7da;
    border: 1px solid #f5c6cb;
    border-radius: 8px;
    padding: 1rem;
    margin: 1rem 0;
    border-left: 4px solid #dc3545;
}
</style>
""", unsafe_allow_html=True)

# Model performance data
MODEL_RESULTS = {
    "basic": {
        "name": "Basic Fine-Tuned GPT-2",
        "rouge1": 0.2479,
        "rouge2": 0.1681,
        "rougeL": 0.1983,
        "latency": 0.791,
        "perplexity": 2.3795,
        "description": "Full model fine-tuning approach with complete parameter updates",
        "model_path": "./mediguide-gpt2-finetuned"
    },
    "prompt": {
        "name": "Prompt-Tuned GPT-2",
        "rouge1": 0.1722,
        "rouge2": 0.0268,
        "rougeL": 0.1060,
        "latency": 1.570,
        "perplexity": 3.8763,
        "description": "Parameter-efficient fine-tuning using virtual prompt tokens",
        "model_path": "./mediguide-gpt2-prompt-tuned-v2"
    },
    "lora": {
        "name": "LoRA Fine-Tuned GPT-2",
        "rouge1": 0.2143,
        "rouge2": 0.1084,
        "rougeL": 0.1429,
        "latency": 1.955,
        "perplexity": 11.4105,
        "description": "Low-Rank Adaptation fine-tuning with efficient parameter updates",
        "model_path": "./mediguide-gpt2-lora"
    }
}

@st.cache_resource
def load_model(model_type):
    """Load the selected model with caching for performance."""
    try:
        model_info = MODEL_RESULTS[model_type]
        model_path = model_info["model_path"]
        
        # Check if model files exist locally
        if not os.path.exists(model_path):
            st.warning(f"⚠️ Model files not found at {model_path}. Please ensure models are available.")
            return None, None, f"Model files not found for {model_info['name']}"
        
        # Load tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model based on type
        if model_type == "basic":
            # Load basic fine-tuned model
            model = GPT2LMHeadModel.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True
            )
        else:
            # Load PEFT models (Prompt-tuned or LoRA)
            base_model = GPT2LMHeadModel.from_pretrained(
                "gpt2",
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                low_cpu_mem_usage=True
            )
            model = PeftModel.from_pretrained(base_model, model_path)
        
        # Move to appropriate device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()
        
        return model, tokenizer, None
        
    except Exception as e:
        error_msg = f"Error loading {model_info['name']}: {str(e)}"
        st.error(error_msg)
        return None, None, error_msg

def generate_response(model, tokenizer, prompt, max_length=150, min_length=40):
    """Generate response using the loaded model."""
    try:
        # Tokenize input
        inputs = tokenizer(prompt, return_tensors="pt")
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate response
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                max_length=max_length,
                min_length=min_length,
                num_return_sequences=1,
                no_repeat_ngram_size=2,
                early_stopping=False,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
                temperature=0.7,
                top_p=0.9
            )
        
        generation_time = time.time() - start_time
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove the input prompt from the response
        if prompt in response:
            response = response.replace(prompt, "").strip()
        
        return response, generation_time
        
    except Exception as e:
        st.error(f"Error generating response: {str(e)}")
        return f"Error generating response: {str(e)}", 0

def download_models_from_drive():
    """Download models from Google Drive if not present locally."""
    # This function would be used to download models from Google Drive
    # You would need to implement this based on your model storage solution
    st.info("📥 Model downloading functionality would be implemented here for production use.")
    pass

# Initialize session state
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = "basic"
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'current_model' not in st.session_state:
    st.session_state.current_model = None
if 'current_tokenizer' not in st.session_state:
    st.session_state.current_tokenizer = None

# App Title
st.markdown('<h1 class="main-header">🏥 MEDIGUIDE</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Medical Question-Answering with Fine-tuned GPT-2 Models</p>', unsafe_allow_html=True)

# Sidebar for model information and selection
st.sidebar.title("📊 Model Information")

# Model selection
st.sidebar.subheader("🔧 Select Model")
selected_model = st.sidebar.selectbox(
    "Choose a model to use:",
    options=["basic", "prompt", "lora"],
    format_func=lambda x: MODEL_RESULTS[x]["name"],
    index=["basic", "prompt", "lora"].index(st.session_state.selected_model)
)

# Check if model selection changed
if selected_model != st.session_state.selected_model:
    st.session_state.selected_model = selected_model
    st.session_state.model_loaded = False
    st.session_state.current_model = None
    st.session_state.current_tokenizer = None

# Display selected model information
current_model_info = MODEL_RESULTS[selected_model]
st.sidebar.markdown(f"### {current_model_info['name']}")
st.sidebar.markdown(f"**Description:** {current_model_info['description']}")

# Model metrics
st.sidebar.markdown("### 📈 Performance Metrics")
col1, col2 = st.sidebar.columns(2)
with col1:
    st.metric("ROUGE-1", f"{current_model_info['rouge1']:.4f}")
    st.metric("ROUGE-L", f"{current_model_info['rougeL']:.4f}")
    st.metric("Perplexity", f"{current_model_info['perplexity']:.4f}")
with col2:
    st.metric("ROUGE-2", f"{current_model_info['rouge2']:.4f}")
    st.metric("Latency", f"{current_model_info['latency']:.3f}s")

# Model loading section
st.sidebar.markdown("### 🔄 Model Status")
if st.sidebar.button("🚀 Load Selected Model", type="primary"):
    with st.spinner(f"Loading {current_model_info['name']}..."):
        model, tokenizer, error = load_model(selected_model)
        if error is None:
            st.session_state.current_model = model
            st.session_state.current_tokenizer = tokenizer
            st.session_state.model_loaded = True
            st.sidebar.success("✅ Model loaded successfully!")
        else:
            st.sidebar.error(f"❌ Failed to load model: {error}")
            st.session_state.model_loaded = False

# Display model status
if st.session_state.model_loaded and st.session_state.current_model is not None:
    st.sidebar.success(f"✅ {current_model_info['name']} is loaded and ready!")
else:
    st.sidebar.warning("⏳ No model loaded. Click 'Load Selected Model' to begin.")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Ask a Medical Question")
    
    # Check if model is loaded
    if not st.session_state.model_loaded or st.session_state.current_model is None:
        st.markdown("""
        <div class="warning-box">
            <strong>⚠️ Model Not Loaded</strong><br>
            Please load a model using the sidebar before asking questions.
        </div>
        """, unsafe_allow_html=True)
    
    # Pre-defined example questions
    example_questions = [
        "List the symptoms of diabetes",
        "What are the symptoms of hypertension?",
        "What are the signs of pneumonia?",
        "How do you treat common cold symptoms?",
        "What are the symptoms of migraine headaches?"
    ]
    
    # Quick select buttons for examples
    st.markdown("**Quick Examples:**")
    cols = st.columns(3)
    for i, question in enumerate(example_questions[:3]):
        with cols[i]:
            if st.button(f"💡 {question[:20]}...", key=f"example_{i}"):
                st.session_state.user_question = question
    
    # Main question input
    if 'user_question' not in st.session_state:
        st.session_state.user_question = ""
    
    user_question = st.text_area(
        "Enter your medical question:",
        value=st.session_state.user_question,
        height=100,
        placeholder="e.g., List the symptoms of diabetes in this format: 'The symptoms of diabetes include [list symptoms]. Consult a healthcare provider for diagnosis.'"
    )
    
    # Advanced settings
    with st.expander("🔧 Advanced Generation Settings"):
        max_length = st.slider("Maximum Response Length", 50, 300, 150, step=10)
        min_length = st.slider("Minimum Response Length", 20, 100, 40, step=5)
        st.info("Adjust these settings to control the length of generated responses.")
    
    # Generate response button
    if st.button("🔍 Generate Answer", type="primary"):
        if not user_question.strip():
            st.warning("Please enter a medical question to get started!")
        elif not st.session_state.model_loaded or st.session_state.current_model is None:
            st.error("Please load a model first using the sidebar.")
        else:
            # Format the prompt based on model type
            if selected_model == "prompt":
                formatted_prompt = f"Answer the medical question accurately: {user_question}"
            else:
                formatted_prompt = f"List the symptoms of {user_question.lower().replace('list the symptoms of', '').replace('what are the symptoms of', '').strip()} in this format: 'The symptoms include [list symptoms]. Consult a healthcare provider for diagnosis.'"
            
            with st.spinner(f"Generating response using {current_model_info['name']}..."):
                response, generation_time = generate_response(
                    st.session_state.current_model,
                    st.session_state.current_tokenizer,
                    formatted_prompt,
                    max_length=max_length,
                    min_length=min_length
                )
                
                # Display the response
                st.markdown("### 🔮 Generated Response")
                st.markdown(f'<div class="generation-output">{response}</div>', unsafe_allow_html=True)
                
                # Show generation metrics
                st.markdown("### 📊 Generation Metrics")
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Response Time", f"{generation_time:.3f}s")
                with metric_cols[1]:
                    st.metric("Model Type", selected_model.upper())
                with metric_cols[2]:
                    st.metric("Word Count", len(response.split()))
                with metric_cols[3]:
                    st.metric("Character Count", len(response))
                
                # Medical disclaimer
                st.markdown("""
                <div class="warning-box">
                    <strong>⚠️ Medical Disclaimer</strong><br>
                    This response is generated by an AI model and is for educational purposes only. 
                    Always consult qualified healthcare professionals for medical advice, diagnosis, and treatment.
                </div>
                """, unsafe_allow_html=True)

with col2:
    st.subheader("📋 Project Overview")
    
    st.markdown("""
    **MEDIGUIDE** is a medical question-answering system that uses fine-tuned GPT-2 models to provide informative responses about medical conditions and symptoms.
    
    ### 🎯 Key Features:
    - **Three Model Variants**: Basic, Prompt-Tuned, and LoRA fine-tuned models
    - **Real Model Inference**: Actual model loading and text generation
    - **Medical Dataset**: Trained on MedQuAD dataset
    - **Performance Metrics**: ROUGE scores, latency, and perplexity evaluation
    - **Interactive Interface**: Professional web interface for medical Q&A
    
    ### 🔧 Technical Details:
    - **Framework**: PyTorch + HuggingFace Transformers
    - **Fine-tuning**: PEFT (Parameter Efficient Fine-Tuning)
    - **Models**: GPT-2 with specialized medical fine-tuning
    - **Caching**: Optimized model loading with Streamlit caching
    
    ### ⚠️ Important Notes:
    - Models need to be available locally or via cloud storage
    - GPU acceleration supported when available
    - Memory optimization for large model deployment
    """)
    
    # System information
    st.subheader("💻 System Information")
    system_info = {
        'PyTorch Available': torch.cuda.is_available() if 'torch' in locals() else "N/A",
        'Device': "CUDA" if torch.cuda.is_available() else "CPU",
        'Model Loaded': "✅ Yes" if st.session_state.model_loaded else "❌ No",
        'Selected Model': current_model_info['name']
    }
    
    for key, value in system_info.items():
        st.text(f"{key}: {value}")
    
    # Model comparison chart
    st.subheader("📊 Model Comparison")
    
    # Create comparison data
    comparison_data = {
        'Model': ['LoRA', 'Prompt', 'Basic'],
        'ROUGE-1': [0.2479, 0.1722, 0.2143],
        'ROUGE-2': [0.1681, 0.0268, 0.1084],
        'ROUGE-L': [0.1983, 0.1060, 0.1429],
        'Latency (s)': [0.791, 1.570, 1.955],
        'Perplexity': [2.3795, 3.8763, 11.4105]
    }
    
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p><strong>MEDIGUIDE Project</strong> | Fine-tuned GPT-2 for Medical Question-Answering</p>
    <p>⚠️ For educational purposes only. Always consult healthcare professionals for medical advice.</p>
    <p>🔬 Real model inference with HuggingFace Transformers and PEFT</p>
</div>
""", unsafe_allow_html=True)
