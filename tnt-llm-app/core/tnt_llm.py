import streamlit as st
import random
import time
from typing import List
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from core.models import Doc
from core.parsers import parse_summary, parse_taxa
from utils.helpers import format_docs, format_taxonomy


def run_tnt_llm_pipeline(documents: List[Doc], config) -> dict:
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        status_text.text("Step 1/4: Summarizing documents...")
        progress_bar.progress(25)
        
        summarized_docs = summarize_documents(documents, config)
        
        status_text.text("Step 2/4: Generating initial taxonomy...")
        progress_bar.progress(50)
        
        taxonomy_result = generate_taxonomy(summarized_docs, config)
        
        status_text.text("Step 3/4: Classifying documents...")
        progress_bar.progress(75)
        
        final_documents = classify_documents(summarized_docs, taxonomy_result)
        
        progress_bar.progress(100)
        status_text.text("Processing complete!")
        
        return {
            "taxonomy_result": taxonomy_result,
            "final_documents": final_documents
        }
        
    except Exception as e:
        st.error(f"Error during processing: {str(e)}")
        return None

def summarize_documents(documents: List[Doc], config) -> List[Doc]:
    try:
        summary_prompt = PromptTemplate(
            template="""Create a brief summary and explanation for this text:

Text: {content}

Please provide:
Summary: [15-20 word summary]
Explanation: [20-30 word explanation]

Summary: """,
            input_variables=["content"]
        )
        
        summary_chain = (summary_prompt | config.model | StrOutputParser())
        
        def parse_summary_output(output_text):
            lines = output_text.split('\n')
            summary = ""
            explanation = ""
            
            for i, line in enumerate(lines):
                line_lower = line.lower()
                if line_lower.startswith('summary:'):
                    summary = line.split(':', 1)[1].strip() if ':' in line else lines[i+1].strip()
                elif line_lower.startswith('explanation:'):
                    explanation = line.split(':', 1)[1].strip() if ':' in line else lines[i+1].strip()
            
            if not summary and lines:
                summary = lines[0].strip()
            if not explanation and len(lines) > 1:
                explanation = ' '.join(lines[1:]).strip()[:200]
                
            return {"summary": summary, "explanation": explanation}
        
        batch_size_processing = min(2, config.batch_size)
        summarized_docs = []
        
        for i in range(0, len(documents), batch_size_processing):
            batch_docs = documents[i:i + batch_size_processing]
            
            for doc in batch_docs:
                try:
                    result = summary_chain.invoke({"content": doc["content"]})
                    parsed = parse_summary_output(result)
                    
                    doc["summary"] = parsed["summary"] or doc["content"][:80] + "..."
                    doc["explanation"] = parsed["explanation"] or "Content analysis"
                    summarized_docs.append(doc)
                    
                except Exception as e:
                    doc["summary"] = doc["content"][:80] + "..."
                    doc["explanation"] = "Auto-generated summary"
                    summarized_docs.append(doc)
                    time.sleep(2)
        
        return summarized_docs
        
    except Exception as e:
        for doc in documents:
            doc["summary"] = doc["content"][:80] + "..."
            doc["explanation"] = "Summary generation failed"
        return documents

def generate_taxonomy(documents: List[Doc], config) -> dict:
    try:
        taxonomy_prompt = PromptTemplate(
            template="""Analyze these document summaries and create {max_num_clusters} meaningful categories:

Document Summaries:
{data_xml}

Create categories that represent the main themes. Format each category as:
<cluster>
    <id>1</id>
    <name>Category Name</name>
    <description>Category description</description>
</cluster>

Taxonomy:""",
            input_variables=["data_xml", "max_num_clusters"]
        )
        
        taxonomy_chain = (taxonomy_prompt | config.model | StrOutputParser() | parse_taxa)
        
        sample_size = min(8, len(documents))
        sample_docs = random.sample(documents, sample_size)
        data_xml = format_docs(sample_docs)
        
        result = taxonomy_chain.invoke({
            "data_xml": data_xml,
            "max_num_clusters": config.max_clusters
        })
        
        # Ensure consistent structure - always return clusters as list of lists
        if "clusters" in result and isinstance(result["clusters"], list):
            if result["clusters"] and not isinstance(result["clusters"][0], list):
                result["clusters"] = [result["clusters"]]
        
        return result
        
    except Exception as e:
        return {
            "clusters": [[
                {"id": "1", "name": "Technology", "description": "Technology, AI, software, gadgets, innovation"},
                {"id": "2", "name": "Business", "description": "Business, finance, economy, markets, companies"},
                {"id": "3", "name": "Health", "description": "Health, medicine, wellness, healthcare, medical"},
                {"id": "4", "name": "Science", "description": "Science, research, environment, discoveries, climate"},
                {"id": "5", "name": "Sports", "description": "Sports, games, athletes, tournaments, competition"}
            ]]
        }
    try:
        taxonomy_prompt = PromptTemplate(
            template="""Analyze these document summaries and create {max_num_clusters} meaningful categories:

Document Summaries:
{data_xml}

Create categories that represent the main themes. Format each category as:
<cluster>
    <id>1</id>
    <name>Category Name</name>
    <description>Category description</description>
</cluster>

Taxonomy:""",
            input_variables=["data_xml", "max_num_clusters"]
        )
        
        taxonomy_chain = (taxonomy_prompt | config.model | StrOutputParser() | parse_taxa)
        
        sample_size = min(8, len(documents))
        sample_docs = random.sample(documents, sample_size)
        data_xml = format_docs(sample_docs)
        
        result = taxonomy_chain.invoke({
            "data_xml": data_xml,
            "max_num_clusters": config.max_clusters
        })
        
        return result
        
    except Exception as e:
        return {
            "clusters": [[
                {"id": "1", "name": "Technology", "description": "Technology, AI, software, gadgets, innovation"},
                {"id": "2", "name": "Business", "description": "Business, finance, economy, markets, companies"},
                {"id": "3", "name": "Health", "description": "Health, medicine, wellness, healthcare, medical"},
                {"id": "4", "name": "Science", "description": "Science, research, environment, discoveries, climate"},
                {"id": "5", "name": "Sports", "description": "Sports, games, athletes, tournaments, competition"}
            ]]
        }

def classify_documents(documents: List[Doc], taxonomy_result: dict) -> List[Doc]:
    try:
        clusters = taxonomy_result["clusters"][0] if taxonomy_result.get("clusters") else []
        final_documents = []
        
        if not clusters:
            for doc in documents:
                doc["category"] = "General"
                doc["cluster_id"] = "1"
                final_documents.append(doc)
            return final_documents
        
        for doc in documents:
            content_lower = doc["content"].lower()
            summary_lower = doc.get("summary", "").lower()
            full_text = content_lower + " " + summary_lower
            
            assigned_cluster = None
            best_match_score = 0
            
            for cluster in clusters:
                cluster_name_lower = cluster["name"].lower()
                cluster_desc_lower = cluster["description"].lower()
                
                keywords = set()
                keywords.update(cluster_name_lower.split())
                keywords.update(cluster_desc_lower.split())
                
                stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
                keywords = [word for word in keywords if word not in stop_words and len(word) > 2]
                
                match_count = 0
                for keyword in keywords:
                    if keyword in full_text:
                        match_count += 1
                
                if match_count > best_match_score:
                    best_match_score = match_count
                    assigned_cluster = cluster
            
            if best_match_score >= 1:
                doc["category"] = assigned_cluster["name"]
                doc["cluster_id"] = assigned_cluster["id"]
            else:
                if clusters:
                    doc["category"] = clusters[0]["name"]
                    doc["cluster_id"] = clusters[0]["id"]
                else:
                    doc["category"] = "General"
                    doc["cluster_id"] = "1"
                    
            final_documents.append(doc)
        
        return final_documents
        
    except Exception as e:
        for doc in documents:
            doc["category"] = "General"
            doc["cluster_id"] = "1"
        return documents