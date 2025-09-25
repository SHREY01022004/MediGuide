import streamlit as st
import os
import json
import time
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import PeftModel
import numpy as np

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
.metric-container {
    display: flex;
    justify-content: space-around;
    margin: 1rem 0;
}
.metric-box {
    text-align: center;
    padding: 1rem;
    border-radius: 8px;
    background-color: #f0f0f0;
    margin: 0 0.5rem;
}
.generation-output {
    background-color: #f5f5f5;
    padding: 1rem;
    border-radius: 8px;
    border-left: 4px solid #1f77b4;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = "basic"
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'model_cache' not in st.session_state:
    st.session_state.model_cache = {}

# App Title
st.markdown('<h1 class="main-header">🏥 MEDIGUIDE</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Medical Question-Answering with Fine-tuned GPT-2 Models</p>', unsafe_allow_html=True)

# Sidebar for model information and selection
st.sidebar.title("📊 Model Information")

# Model performance data
model_results = {
    "basic": {
        "name": "Basic Fine-Tuned GPT-2",
        "rouge1": 0.2479,
        "rouge2": 0.1681,
        "rougeL": 0.1983,
        "latency": 0.791,
        "perplexity": 2.3795,
        "description": "Full model fine-tuning approach with complete parameter updates"
    },
    "prompt": {
        "name": "Prompt-Tuned GPT-2",
        "rouge1": 0.1722,
        "rouge2": 0.0268,
        "rougeL": 0.1060,
        "latency": 1.570,
        "perplexity": 3.8763,
        "description": "Parameter-efficient fine-tuning using virtual prompt tokens"
    },
    "lora": {
        "name": "LoRA Fine-Tuned GPT-2",
        "rouge1": 0.2143,
        "rouge2": 0.1084,
        "rougeL": 0.1429,
        "latency": 1.955,
        "perplexity": 11.4105,
        "description": "Low-Rank Adaptation fine-tuning with efficient parameter updates"
    }
}

# Model selection
st.sidebar.subheader("🔧 Select Model")
selected_model = st.sidebar.selectbox(
    "Choose a model to use:",
    options=["basic", "prompt", "lora"],
    format_func=lambda x: model_results[x]["name"],
    index=["basic", "prompt", "lora"].index(st.session_state.selected_model)
)
st.session_state.selected_model = selected_model

# Display selected model information
current_model = model_results[selected_model]
st.sidebar.markdown(f"### {current_model['name']}")
st.sidebar.markdown(f"**Description:** {current_model['description']}")

# Model metrics
st.sidebar.markdown("### 📈 Performance Metrics")
col1, col2 = st.sidebar.columns(2)
with col1:
    st.metric("ROUGE-1", f"{current_model['rouge1']:.4f}")
    st.metric("ROUGE-L", f"{current_model['rougeL']:.4f}")
    st.metric("Perplexity", f"{current_model['perplexity']:.4f}")
with col2:
    st.metric("ROUGE-2", f"{current_model['rouge2']:.4f}")
    st.metric("Latency", f"{current_model['latency']:.3f}s")

# Warning about model loading
st.sidebar.warning("⚠️ Note: Due to Streamlit Cloud limitations, actual model inference is simulated. In a production environment, models would be loaded and used for real inference.")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Ask a Medical Question")
    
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
    
    # Generate response button
    if st.button("🔍 Generate Answer", type="primary"):
        if user_question.strip():
            with st.spinner(f"Generating response using {current_model['name']}..."):
                # Simulate processing time based on model latency
                time.sleep(current_model['latency'])
                
                # Simulated responses based on the model type and question
                if "diabetes" in user_question.lower():
                    if selected_model == "basic":
                        response = """The symptoms of diabetes include being very thirsty, frequent urination, feeling very hungry or tired, losing weight without trying, having sores that heal slowly, having dry, itchy skin, loss of feeling or tingling in the feet, and having blurry eyesight. Consult a healthcare provider for diagnosis.
                        
Additional symptoms may include frequent infections, slow-healing cuts or bruises, and areas of darkened skin. Type 1 diabetes symptoms often develop quickly over weeks, while Type 2 diabetes symptoms develop more slowly."""
                    elif selected_model == "prompt":
                        response = """Answer the medical question accurately: The symptoms of diabetes include excessive thirst, frequent urination, unexplained weight loss, fatigue, and blurred vision. Consult a healthcare provider for proper diagnosis and treatment."""
                    else:  # lora
                        response = """The symptoms of diabetes include increased thirst and urination, weight loss, fatigue, blurred vision, slow-healing sores, and frequent infections. Early detection is important. Consult a healthcare provider for diagnosis."""
                
                elif "hypertension" in user_question.lower():
                    if selected_model == "basic":
                        response = """The symptoms of hypertension often include headaches, shortness of breath, nosebleeds, chest pain, vision changes, and blood in the urine. However, high blood pressure is often called the "silent killer" because many people have no symptoms at all. Regular blood pressure monitoring is essential. Consult a healthcare provider for diagnosis."""
                    elif selected_model == "prompt":
                        response = """Answer the medical question accurately: Hypertension symptoms may include headaches, dizziness, chest pain, and shortness of breath, but often there are no symptoms. Regular monitoring is important. Consult a healthcare provider."""
                    else:  # lora
                        response = """Hypertension symptoms can include severe headaches, chest pain, difficulty breathing, and vision problems. Many people have no symptoms. Regular blood pressure checks are crucial. Consult a healthcare provider for diagnosis."""
                
                elif "pneumonia" in user_question.lower():
                    if selected_model == "basic":
                        response = """The symptoms of pneumonia include cough with phlegm or pus, fever, chills, difficulty breathing, chest pain when breathing or coughing, nausea, vomiting, and fatigue. In older adults, symptoms may be less obvious and include confusion or changes in mental awareness. Consult a healthcare provider for diagnosis."""
                    elif selected_model == "prompt":
                        response = """Answer the medical question accurately: Pneumonia symptoms include persistent cough, fever, chills, chest pain, and difficulty breathing. Seek immediate medical attention if symptoms are severe. Consult a healthcare provider."""
                    else:  # lora
                        response = """Pneumonia signs include productive cough, high fever, chest pain, shortness of breath, and fatigue. Symptoms can vary by age and health status. Consult a healthcare provider for proper diagnosis and treatment."""
                
                else:
                    # Generic medical response
                    if selected_model == "basic":
                        response = f"""Based on your question about medical symptoms, I recommend consulting with a healthcare provider for accurate diagnosis and treatment recommendations. Medical conditions can vary greatly between individuals, and proper evaluation by a qualified medical professional is essential for your health and safety."""
                    elif selected_model == "prompt":
                        response = f"""Answer the medical question accurately: For specific medical concerns, it's important to consult with a healthcare provider who can provide personalized medical advice based on your individual situation."""
                    else:  # lora
                        response = f"""Medical symptoms can be complex and vary between individuals. For the most accurate information and appropriate treatment, please consult with a qualified healthcare provider."""
                
                # Display the response
                st.markdown("### 🔮 Generated Response")
                st.markdown(f'<div class="generation-output">{response}</div>', unsafe_allow_html=True)
                
                # Show generation metrics
                st.markdown("### 📊 Generation Metrics")
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Response Time", f"{current_model['latency']:.3f}s")
                with metric_cols[1]:
                    st.metric("Model Type", selected_model.upper())
                with metric_cols[2]:
                    st.metric("Word Count", len(response.split()))
                with metric_cols[3]:
                    st.metric("Character Count", len(response))
        else:
            st.warning("Please enter a medical question to get started!")

with col2:
    st.subheader("📋 Project Overview")
    
    st.markdown("""
    **MEDIGUIDE** is a medical question-answering system that uses fine-tuned GPT-2 models to provide informative responses about medical conditions and symptoms.
    
    ### 🎯 Key Features:
    - **Three Model Variants**: Basic, Prompt-Tuned, and LoRA fine-tuned models
    - **Medical Dataset**: Trained on MedQuAD dataset
    - **Performance Evaluation**: ROUGE scores, latency, and perplexity metrics
    - **Interactive Interface**: Easy-to-use web interface for medical Q&A
    
    ### ⚠️ Important Disclaimer:
    This tool is for educational and informational purposes only. Always consult qualified healthcare professionals for medical advice, diagnosis, and treatment.
    """)
    
    # Model comparison chart
    st.subheader("📊 Model Comparison")
    
    # Create comparison data
    comparison_data = {
        'Model': ['Basic', 'Prompt', 'LoRA'],
        'ROUGE-1': [0.2479, 0.1722, 0.2143],
        'ROUGE-2': [0.1681, 0.0268, 0.1084],
        'ROUGE-L': [0.1983, 0.1060, 0.1429],
        'Latency (s)': [0.791, 1.570, 1.955],
        'Perplexity': [2.3795, 3.8763, 11.4105]
    }
    
    # Display metrics as a table
    import pandas as pd
    df = pd.DataFrame(comparison_data)
    st.dataframe(df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p><strong>MEDIGUIDE Project</strong> | Fine-tuned GPT-2 for Medical Question-Answering</p>
    <p>⚠️ For educational purposes only. Always consult healthcare professionals for medical advice.</p>
</div>
""", unsafe_allow_html=True)