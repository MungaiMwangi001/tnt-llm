import streamlit as st
from config.settings import get_model_settings
from ui.visualization import create_category_distribution
import pandas as pd
import json
import time

def render_header():
    """Render main header and description"""
    st.markdown('<div class="main-header">TNT-LLM: Taxonomy & Text Classification</div>', unsafe_allow_html=True)
    st.markdown("""
    **TNT-LLM** is a two-phase framework that automatically generates taxonomies and performs text classification using Large Language Models.

    - **Phase 1**: Taxonomy Generation - LLM analyzes documents to create a structured taxonomy
    - **Phase 2**: Text Classification - Uses the taxonomy to classify documents efficiently
    
    *Now with Hugging Face dataset integration!*
    """)

def render_sidebar():
    """Render sidebar configuration"""
    return get_model_settings()

def render_results():
    """Render processing results"""
    st.markdown("## Step 3: Results & Analysis")
    
    taxonomy_result = st.session_state.get('taxonomy_result', {})
    final_documents = st.session_state.get('final_documents', [])
    
    render_taxonomy(taxonomy_result)
    render_classification_results(final_documents)
    render_download_section(final_documents, taxonomy_result)

def render_taxonomy(taxonomy_result):
    """Display generated taxonomy"""
    st.markdown("### Generated Taxonomy")
    
    if taxonomy_result and "clusters" in taxonomy_result:
        # Fix: Handle both nested and flat cluster structures
        clusters = taxonomy_result["clusters"]
        
        # If clusters is a list of lists (nested), take the first element
        if clusters and isinstance(clusters, list) and len(clusters) > 0:
            if isinstance(clusters[0], list):
                clusters = clusters[0]
        
        if not clusters:
            st.warning("No taxonomy clusters were generated.")
            return
        
        st.success(f"🎉 Generated {len(clusters)} taxonomy categories")
        
        for cluster in clusters:
            # Ensure cluster is a dictionary and has the required keys
            if isinstance(cluster, dict) and 'name' in cluster:
                with st.container():
                    st.markdown(f"""
                    <div class="cluster-card">
                        <h4> {cluster.get('name', 'Unnamed Category')}</h4>
                        <p><strong>ID:</strong> {cluster.get('id', 'N/A')}</p>
                        <p><strong>Description:</strong> {cluster.get('description', 'No description')}</p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning(f"Invalid cluster format: {cluster}")
    else:
        st.error("No taxonomy results available.")

def render_classification_results(final_documents):
    """Display classification results"""
    st.markdown("### Document Classification Results")
    
    if not final_documents:
        st.warning("No classified documents available.")
        return
    
    # Create results dataframe
    results_data = []
    for doc in final_documents[:20]:  # Show first 20 results
        row = {
            'ID': doc.get('id', 'N/A'),
            'Content Preview': doc.get('content', '')[:100] + '...' if doc.get('content') and len(doc.get('content', '')) > 100 else doc.get('content', 'No content'),
            'Category': doc.get('category', 'Uncategorized'),
            'Cluster ID': doc.get('cluster_id', 'N/A'),
        }
        
        # Add summary if available
        if 'summary' in doc:
            row['Summary'] = doc['summary'][:50] + '...' if len(doc['summary']) > 50 else doc['summary']
        
        results_data.append(row)
    
    results_df = pd.DataFrame(results_data)
    st.dataframe(results_df, use_container_width=True)
    
    # Show statistics
    total_docs = len(final_documents)
    categorized_docs = sum(1 for doc in final_documents if doc.get('category') and doc.get('category') != 'Uncategorized')
    uncategorized_docs = total_docs - categorized_docs
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Documents", total_docs)
    with col2:
        st.metric("Categorized", categorized_docs)
    with col3:
        st.metric("Uncategorized", uncategorized_docs)
    
    # Category distribution chart
    st.markdown("### Category Distribution")
    fig_pie = create_category_distribution(final_documents)
    st.plotly_chart(fig_pie, use_container_width=True)

def render_download_section(final_documents, taxonomy_result):
    """Render download options"""
    st.markdown("### Download Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV download
        if final_documents:
            download_df = pd.DataFrame([{
                'ID': doc.get('id', ''),
                'Content': doc.get('content', ''),
                'Summary': doc.get('summary', ''),
                'Category': doc.get('category', 'Uncategorized'),
                'Cluster_ID': doc.get('cluster_id', '0'),
                'Explanation': doc.get('explanation', '')
            } for doc in final_documents])
            
            csv_data = download_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv_data,
                file_name="tnt_llm_classification_results.csv",
                mime="text/csv",
                use_container_width=True
            )
    
    with col2:
        # JSON download (taxonomy)
        if taxonomy_result and "clusters" in taxonomy_result:
            # Fix: Handle cluster structure for JSON download
            clusters = taxonomy_result["clusters"]
            if clusters and isinstance(clusters, list) and len(clusters) > 0:
                if isinstance(clusters[0], list):
                    clusters = clusters[0]
            
            taxonomy_data = {
                "taxonomy": clusters,
                "metadata": {
                    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "total_documents": len(final_documents),
                    "model_used": st.session_state.get('model_name', 'Unknown')
                }
            }
            
            st.download_button(
                label=" Download Taxonomy as JSON",
                data=json.dumps(taxonomy_data, indent=2),
                file_name="tnt_llm_taxonomy.json",
                mime="application/json",
                use_container_width=True
            )

def render_instructions(model):
    """Render getting started instructions"""
    st.markdown("## Getting Started")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ###  Data Sources
        1. **Hugging Face**: Use the default news dataset
        2. **Upload Your Data**: CSV, JSON, or text files
        3. **Sample Data**: Built-in demonstration data
        """)
    
    with col2:
        st.markdown("""
        ###  Configuration
        1. Enter your Groq API key
        2. Select LLM model
        3. Adjust processing parameters
        4. Choose data source
        """)
    
    with col3:
        st.markdown("""
        ###  Processing
        1. Click 'Start Taxonomy Generation'
        2. View generated taxonomy
        3. Explore classification results
        4. Download results
        """)
    
    # Model status
    if model is None:
        st.error(" Model not initialized. Please check your API key.")
    else:
        st.success("Model ready for processing")
    
    # Hugging Face dataset info
    st.info("""
    **Default Dataset Info**: Using 'okite97/news-data' from Hugging Face. 
    This dataset contains news articles that will be automatically categorized into meaningful topics.
    """)