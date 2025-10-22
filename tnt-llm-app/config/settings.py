import os
import streamlit as st
from langchain_groq import ChatGroq
from typing import NamedTuple

class ModelConfig(NamedTuple):
    model_name: str
    api_key: str
    batch_size: int
    max_clusters: int
    data_source: str  # 'huggingface', 'upload', 'sample'
    model: any = None

@st.cache_resource
def initialize_model(model_name, api_key):
    if not api_key:
        return None
    try:
        return ChatGroq(
            model=model_name,
            temperature=0.0,
            api_key=api_key
        )
    except Exception as e:
        st.error(f"Error initializing model: {e}")
        return None

def initialize_app():
    """Initialize Streamlit app configuration"""
    st.set_page_config(
        page_title="TNT-LLM: Taxonomy & Text Classification",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

def get_model_settings():
    """Get model configuration from sidebar"""
    st.sidebar.title("Configuration")
    st.sidebar.markdown("### Model Settings")
    
    model_option = st.sidebar.selectbox(
        "Select LLM Model",
        ["llama-3.1-8b-instant", "mixtral-8x7b-32768", "gemma-7b-it"]
    )
    
    api_key = st.sidebar.text_input("Groq API Key", type="password", 
                                   value=os.getenv("GROQ_API_KEY", ""))
    
    st.sidebar.markdown("### Data Source")
    data_source = st.sidebar.radio(
        "Select Data Source",
        ["Hugging Face Dataset", "Upload Your Data", "Use Sample Data"],
        help="Choose where to load your data from"
    )
    
    # Map radio selection to internal values
    data_source_map = {
        "Hugging Face Dataset": "huggingface",
        "Upload Your Data": "upload", 
        "Use Sample Data": "sample"
    }
    
    st.sidebar.markdown("### Processing Parameters")
    batch_size = st.sidebar.slider("Batch Size", min_value=2, max_value=20, value=5)
    max_clusters = st.sidebar.slider("Max Clusters", min_value=5, max_value=30, value=15)
    
    model = initialize_model(model_option, api_key)
    
    return ModelConfig(
        model_name=model_option,
        api_key=api_key,
        batch_size=batch_size,
        max_clusters=max_clusters,
        data_source=data_source_map[data_source],
        model=model
    )