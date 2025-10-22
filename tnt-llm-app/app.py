import streamlit as st
from config.settings import initialize_app, get_model_settings
from config.styles import apply_custom_css
from data.loader import load_sample_data, process_uploaded_file, load_huggingface_data, get_dataset_info
from ui.components import render_sidebar, render_header, render_results, render_instructions
from core.tnt_llm import run_tnt_llm_pipeline

def main():
    # Initialize app configuration
    initialize_app()
    apply_custom_css()
    
    # Render UI components
    render_header()
    
    # Sidebar configuration
    config = render_sidebar()
    
    # Step 1: Data loading
    st.markdown("## Step 1: Load Your Data")
    documents = load_data_section(config.data_source)
    
    if not documents:
        st.warning("No documents loaded. Please check your data source selection.")
        return
    
    # Display dataset preview and info
    display_data_preview(documents)
    
    # Step 2: Taxonomy generation
    st.markdown("## Step 2: Generate Taxonomy")
    if st.button("Start Taxonomy Generation", type="primary") and config.model is not None:
        if not config.api_key:
            st.error("Please enter your Groq API key in the sidebar")
            return
        
        with st.spinner("Running TNT-LLM pipeline..."):
            results = run_tnt_llm_pipeline(documents, config)
        
        if results:
            st.session_state.update(results)
            st.session_state.processing_complete = True
            st.success("Taxonomy generation completed successfully!")
    
    # Step 3: Results display
    if st.session_state.get('processing_complete', False):
        render_results()
    else:
        render_instructions(config.model)

def load_data_section(data_source):
    """Handle data loading based on user selection"""
    if data_source == "huggingface":
        st.info(" Loading default dataset: 'okite97/news-data' from Hugging Face")
        return load_huggingface_data(sample_size=50)  # Limit for demo purposes
    elif data_source == "upload":
        return process_uploaded_file()
    else:  # sample
        st.info(" Using built-in sample dataset for demonstration")
        return load_sample_data()

def display_data_preview(documents):
    """Display preview and information about loaded documents"""
    import pandas as pd
    
    # Get dataset info
    info = get_dataset_info(documents)
    
    # Display dataset statistics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Documents", info.get("total_documents", 0))
    with col2:
        st.metric("Avg Content Length", f"{info.get('average_content_length', 0)} chars")
    with col3:
        additional_fields = info.get("additional_fields", [])
        st.metric("Additional Fields", len(additional_fields))
    
    # Show additional fields if any
    if additional_fields:
        st.info(f" Additional fields detected: {', '.join(additional_fields)}")
    
    # Display dataset preview
    st.markdown("### Dataset Preview")
    
    # Create preview dataframe
    preview_data = []
    for doc in documents[:5]:  # Show first 5 documents
        row = {
            "ID": doc["id"],
            "Content Preview": doc["content"][:100] + "..." if len(doc["content"]) > 100 else doc["content"]
        }
        # Add up to 3 additional fields
        additional_added = 0
        for key in doc.keys():
            if key not in ['id', 'content'] and additional_added < 3:
                row[key] = str(doc[key])[:50] + "..." if len(str(doc[key])) > 50 else str(doc[key])
                additional_added += 1
        preview_data.append(row)
    
    preview_df = pd.DataFrame(preview_data)
    st.dataframe(preview_df, use_container_width=True)

if __name__ == "__main__":
    main()