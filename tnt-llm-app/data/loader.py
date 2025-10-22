import streamlit as st
import pandas as pd
import json
from typing import List, Dict, Optional
from datasets import load_dataset
import tempfile
import os

@st.cache_data(show_spinner=False)
def load_huggingface_data(dataset_name: str = "okite97/news-data", 
                         split: str = "train",
                         sample_size: Optional[int] = 100) -> List[Dict]:
    """
    Load dataset from Hugging Face
    """
    try:
        with st.spinner(f"Loading dataset {dataset_name} from Hugging Face..."):
            dataset = load_dataset(dataset_name, split=split)
            
            # Take a sample if specified
            if sample_size and len(dataset) > sample_size:
                dataset = dataset.select(range(sample_size))
            
            documents = []
            
            # Handle different dataset structures
            if 'text' in dataset.column_names:
                text_column = 'text'
            elif 'content' in dataset.column_names:
                text_column = 'content'
            elif 'article' in dataset.column_names:
                text_column = 'article'
            else:
                # Use the first column that contains string data
                text_column = None
                for col in dataset.column_names:
                    if dataset.features[col].dtype == 'string':
                        text_column = col
                        break
                
                if text_column is None:
                    # Fallback to the first column
                    text_column = dataset.column_names[0]
            
            st.info(f"Using column '{text_column}' for text content")
            
            for i, item in enumerate(dataset):
                doc = {
                    "id": str(i),
                    "content": str(item[text_column]) if text_column in item else str(item)
                }
                
                # Add additional fields if available
                if 'title' in item:
                    doc["title"] = item['title']
                if 'category' in item:
                    doc["original_category"] = item['category']
                if 'summary' in item:
                    doc["original_summary"] = item['summary']
                    
                documents.append(doc)
            
            return documents
            
    except Exception as e:
        st.error(f"Error loading Hugging Face dataset: {e}")
        st.info("Falling back to sample data")
        return load_sample_data()

@st.cache_data
def load_sample_data() -> List[Dict]:
    """Load sample news dataset"""
    return [
        {
            "id": "1",
            "content": "Tech giant Apple announces new iPhone with advanced AI features. The latest model includes improved camera technology and longer battery life.",
            "title": "Apple Announces New iPhone"
        },
        {
            "id": "2",
            "content": "Climate summit concludes with new emissions targets. World leaders agree to reduce carbon emissions by 50% by 2030.",
            "title": "Climate Summit Sets New Targets"
        },
        {
            "id": "3", 
            "content": "Stock market reaches all-time high amid economic recovery. Technology and healthcare sectors lead the gains.",
            "title": "Stock Market Hits Record High"
        },
        {
            "id": "4",
            "content": "New study reveals benefits of Mediterranean diet for heart health. Research shows significant reduction in cardiovascular risks.",
            "title": "Mediterranean Diet Study"
        },
        {
            "id": "5",
            "content": "Electric vehicle sales surge as consumers embrace sustainable transportation. Major automakers report record quarterly sales.",
            "title": "Electric Vehicle Sales Surge"
        }
    ]

def process_uploaded_file() -> List[Dict]:
    """Process uploaded CSV, JSON, or text file"""
    uploaded_file = st.file_uploader(
        "Upload your dataset", 
        type=['csv', 'json', 'txt'],
        help="Upload CSV (with 'text' column), JSON, or text files"
    )
    
    if uploaded_file is not None:
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            
            if file_extension == 'csv':
                df = pd.read_csv(uploaded_file)
                
                # Try to find text column
                text_columns = ['text', 'content', 'article', 'body', 'message', 'review']
                text_column = None
                
                for col in text_columns:
                    if col in df.columns:
                        text_column = col
                        break
                
                if text_column is None:
                    # Use first string column
                    for col in df.columns:
                        if df[col].dtype == 'object':
                            text_column = col
                            break
                
                if text_column is None:
                    st.error("Could not find a suitable text column in the CSV file")
                    return []
                
                st.info(f"Using column '{text_column}' for text content")
                
                documents = []
                for i, row in df.iterrows():
                    doc = {
                        "id": str(i),
                        "content": str(row[text_column])
                    }
                    
                    # Add other columns as metadata
                    for col in df.columns:
                        if col != text_column:
                            doc[col] = row[col]
                    
                    documents.append(doc)
                
                return documents
                
            elif file_extension == 'json':
                data = json.load(uploaded_file)
                documents = []
                
                if isinstance(data, list):
                    for i, item in enumerate(data):
                        if isinstance(item, str):
                            doc = {"id": str(i), "content": item}
                        else:
                            doc = {"id": str(i), "content": str(item)}
                            # Add all fields
                            for key, value in item.items():
                                if key != 'content':
                                    doc[key] = value
                        documents.append(doc)
                elif isinstance(data, dict):
                    # Assume it's a dictionary of documents
                    for key, value in data.items():
                        if isinstance(value, str):
                            doc = {"id": key, "content": value}
                        else:
                            doc = {"id": key, "content": str(value)}
                        documents.append(doc)
                
                return documents
                
            elif file_extension == 'txt':
                content = uploaded_file.read().decode('utf-8')
                # Split by lines or paragraphs
                lines = content.split('\n')
                documents = []
                for i, line in enumerate(lines):
                    if line.strip():  # Skip empty lines
                        documents.append({
                            "id": str(i),
                            "content": line.strip()
                        })
                return documents
                
        except Exception as e:
            st.error(f"Error reading file: {e}")
            return []
    
    return []

def get_dataset_info(documents: List[Dict]) -> Dict:
    """Get information about the loaded dataset"""
    if not documents:
        return {}
    
    total_docs = len(documents)
    avg_length = sum(len(doc.get('content', '')) for doc in documents) / total_docs
    sample_content = documents[0].get('content', '')[:100] + '...' if documents else ''
    
    # Count additional fields
    additional_fields = set()
    for doc in documents[:5]:  # Check first 5 documents
        for key in doc.keys():
            if key not in ['id', 'content']:
                additional_fields.add(key)
    
    return {
        "total_documents": total_docs,
        "average_content_length": round(avg_length, 2),
        "sample_content": sample_content,
        "additional_fields": list(additional_fields)
    }