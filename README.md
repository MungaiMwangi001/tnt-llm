TNT-LLM: Taxonomy & Text Classification Framework
=================================================

### Table of Contents
--------------------

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Solution](#solution)
- [Applications](#applications)
- [Project Structure](#project-structure)
- [Technical Approach](#technical-approach)
- [Non-Technical Overview](#non-technical-overview)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Configuration](#configuration)

    

### Project Overview
-------------------

**TNT-LLM** (Taxonomy aNd Text Classification using Large Language Models) is an innovative two-phase framework that automatically generates structured taxonomies from unstructured text data and performs intelligent text classification. Built with modern AI technologies including Streamlit, LangChain, and Groq's high-performance LLMs, this tool democratizes advanced text analysis for both technical and non-technical users.

### Problem Statement
-------------------

#### The Challenge of Unstructured Text Data

In today's data-driven world, organizations face several critical challenges:

1.  **Information Overload**: Massive volumes of unstructured text data from sources like customer feedback, documents, emails, and social media
    
2.  **Manual Taxonomy Creation**: Traditional taxonomy development requires extensive domain expertise and is time-consuming
    
3.  **Scalability Issues**: Manual classification doesn't scale with growing data volumes
    
4.  **Domain Adaptation**: Pre-built classification systems often don't fit specific organizational needs
    
5.  **Expert Dependency**: Organizations rely heavily on subject matter experts for categorization
    

### Real-World Pain Points

*   **Customer Support**: Thousands of support tickets without systematic categorization
    
*   **Research**: Academic papers and research documents needing thematic organization
    
*   **E-commerce**: Product reviews and feedback requiring sentiment and topic analysis
    
*   **Content Management**: Digital assets needing automated tagging and classification
    
*   **Business Intelligence**: Market intelligence reports requiring structured analysis
    

### Solution
-----------

#### Two-Phase Intelligent Framework

TNT-LLM addresses these challenges through an automated, intelligent two-phase approach:

##### Phase 1: Taxonomy Generation

*   **Automatic Category Discovery**: LLM analyzes document content to identify natural groupings and themes
    
*   **Structured Taxonomy Creation**: Generates hierarchical category structures with meaningful names and descriptions
    
*   **Domain Adaptation**: Automatically adapts to specific domains and content types
    
*   **Scalable Processing**: Handles datasets of varying sizes through intelligent batching
    

##### Phase 2: Text Classification

*   **Intelligent Assignment**: Uses the generated taxonomy to classify individual documents
    
*   **Context-Aware Categorization**: Considers document content, context, and relationships
    
*   **Confidence Scoring**: Provides transparent reasoning for classification decisions
    
*   **Batch Processing**: Efficiently processes large document collections
    

### Applications
---------------

### Enterprise Use Cases

#### Customer Experience

*   **Support Ticket Categorization**: Automatically route tickets to appropriate teams
    
*   **Feedback Analysis**: Categorize customer feedback into product features, service issues, billing questions
    
*   **Survey Response Analysis**: Process open-ended survey responses at scale
    

#### Content Management

*   **Document Organization**: Automatically tag and categorize internal documents
    
*   **Knowledge Base Management**: Structure knowledge articles for better discoverability
    
*   **Digital Asset Classification**: Organize marketing materials, presentations, and reports
    

#### Business Intelligence

*   **Market Research**: Categorize competitor analysis and market reports
    
*   **News Monitoring**: Automatically classify industry news and updates
    
*   **Social Media Analysis**: Organize social media mentions by topics and sentiment
    

#### Research & Academia

*   **Literature Review**: Categorize research papers by methodology, topics, and findings
    
*   **Grant Proposal Management**: Organize proposals by research areas and funding sources
    
*   **Thematic Analysis**: Identify emerging themes in qualitative research data
    

###  Technical Applications

#### Data Science & ML

*   **Training Data Preparation**: Generate labeled datasets for supervised learning
    
*   **Feature Engineering**: Create categorical features from unstructured text
    
*   **Model Evaluation**: Compare LLM classification with traditional ML approaches
    

#### Software Development

*   **Bug Report Triage**: Automatically categorize software issues and feature requests
    
*   **Code Documentation**: Organize documentation by functional areas
    
*   **API Management**: Categorize API endpoints and usage patterns
    

### Project Structure
--------------------

```bash

```text
tnt-llm-app/
├──  app.py                 # Main Streamlit application entry point
├──  config/
│   ├── __init__.py
│   ├── settings.py           # Application configuration and model settings
│   └── styles.py             # CSS styling and UI theme configuration
├──  core/
│   ├── __init__.py
│   ├── models.py             # Data models, TypedDict classes, and type definitions
│   ├── tnt_llm.py            # Core TNT-LLM processing pipeline logic
│   └── parsers.py            # XML parsing and output formatting functions
├──  data/
│   ├── __init__.py
│   └── loader.py             # Data loading, sample datasets, and file processing
├──  ui/
│   ├── __init__.py
│   ├── components.py         # Reusable UI components and layout templates
│   └── visualization.py      # Plotly charts and data visualization functions
├──  utils/
│   ├── __init__.py
│   └── helpers.py            # Utility functions and helper methods
├──  tests/
│   ├── __init__.py
│   ├── conftest.py           # Global pytest configuration and fixtures
│   └── test_app.py           # Unit tests for the app module
├──  requirements.txt        # Python dependencies
├──  pytest.ini              # Pytest configuration file
└──  README.md               # Project documentation
```


### Detailed Module Descriptions

####  app.py (Main Application)

**Purpose**: Application entry point and main controller

*   **Responsibilities**:
    
    *   Initialize Streamlit application
        
    *   Coordinate between different modules
        
    *   Manage application workflow and user journey
        
    *   Handle session state management
        
*   **Key Features**:
    
    *   Main application loop
        
    *   Progress tracking
        
    *   Error handling and user feedback
        

####  config/ (Configuration)

**Purpose**: Application configuration and settings management

**settings.py**:

*   Model configuration and initialization
    
*   API key management
    
*   Processing parameters (batch size, cluster limits)
    
*   Environment variable handling
    

**styles.py**:

*   Custom CSS styling
    
*   UI theme configuration
    
*   Responsive design elements
    

####  core/ (Business Logic)

**Purpose**: Core TNT-LLM algorithm implementation

**models.py**:

*   Data structure definitions (Doc, TaxonomyGenerationState)
    
*   Type hints and validation
    
*   Data transfer objects
    

**tnt\_llm.py**:

*   Main processing pipeline
    
*   Document summarization logic
    
*   Taxonomy generation algorithms
    
*   Classification engine
    

**parsers.py**:

*   XML output parsing from LLM responses
    
*   Data extraction and validation
    
*   Output formatting
    

####  data/ (Data Management)

**Purpose**: Data loading and processing

**loader.py**:

*   Sample dataset management
    
*   File upload processing (CSV, JSON)
    
*   Data validation and cleaning
    
*   Dataset preview generation
    

#### ui/ (User Interface)

**Purpose**: User interface components and visualization

**components.py**:

*   Reusable UI elements (headers, cards, forms)
    
*   Results display components
    
*   Download functionality
    
*   User instructions and guides
    

**visualization.py**:

*   Chart generation (pie charts, distributions)
    
*   Data visualization components
    
*   Interactive plot elements
    

#### utils/ (Utilities)

**Purpose**: Helper functions and utilities

**helpers.py**:

*   Text formatting functions
    
*   XML generation utilities
    
*   Common helper methods
    

## Technical Approach
---------------------

### Architecture Overview

TNT-LLM follows a modular microservices-inspired architecture within a single application:

```text
User Interface (Streamlit)
         ↓
Application Controller (app.py)
         ↓
Orchestration Layer
         ↓
[Processing Pipeline]
      ↓           ↓
Data Layer     Business Logic
      ↓           ↓
External Services (Groq API)
```

### Core Algorithms

#### 1\. Document Summarization

```python
# Multi-stage Summarization Process

# Step 1: Document input
# Step 2: Content extraction
# Step 3: LLM summarization
# Step 4: Structured output generation

document → content extraction → LLM summarization → structured output
```


**Key Features**:

*   Context-aware summarization
    
*   Explanation generation
    
*   Batch processing for efficiency
    

#### 2\. Taxonomy Generation
```python
# Hierarchical Clustering Approach

# Step 1: Generate summaries
# Step 2: Perform pattern recognition
# Step 3: Propose categories
# Step 4: Refine categories
# Step 5: Build final taxonomy

summaries → pattern recognition → category proposal → refinement → final taxonomy
```


**Algorithm Characteristics**:

*   Uses TF-IDF for initial feature extraction
    
*   Implements semantic clustering
    
*   Applies LLM-based category naming and description
    

#### 3\. Classification Engine



**Classification Methods**:

*   Keyword-based matching
    
*   Semantic similarity
    
*   Context-aware assignment
    
*   Fallback mechanisms
    

### Technology Stack

#### Frontend

*   **Streamlit**: Reactive web application framework
    
*   **Plotly**: Interactive data visualization
    
*   **Custom CSS**: Enhanced UI/UX styling
    

#### Backend & Processing

*   **LangChain**: LLM orchestration and prompt management
    
*   **Groq API**: High-performance LLM inference
    
*   **Pandas**: Data manipulation and analysis
    
*   **Scikit-learn**: Machine learning utilities
    

#### Data Processing

*   **TF-IDF Vectorization**: Text feature extraction
    
*   **t-SNE**: Dimensionality reduction for visualization
    
*   **JSON/CSV**: Data serialization formats
    

### Performance Optimizations

1.  **Intelligent Batching**: Dynamic batch sizing based on API limits
    
2.  **Caching**: Results caching for repeated operations
    
3.  **Progress Tracking**: Real-time progress updates for long operations
    
4.  **Error Handling**: Graceful degradation and retry mechanisms
    

### Non-Technical Overview
-------------------------

### How TNT-LLM Works (Simple Explanation)

Imagine you have a large collection of books and you want to organize them into a library. TNT-LLM does this automatically:

#### Step 1: Understanding the Content

The system reads through your documents and creates short summaries, much like reading the back cover of a book to understand what it's about.

#### Step 2: Creating the Bookshelf Categories

Instead of using pre-defined categories like "Fiction" and "Non-Fiction," the system looks at all your books and creates custom categories that naturally fit your collection. It might create categories like "Business Strategy," "Technical Guides," or "Customer Stories" based on what it finds.

#### Step 3: Organizing the Books

Once the categories are created, the system places each book (document) into the most appropriate category, just like a librarian would organize books on shelves.

### Business Value Proposition

####  For Business Users

*   **No Technical Expertise Required**: Intuitive interface that anyone can use
    
*   **Rapid Insights**: Go from raw data to organized taxonomy in minutes, not weeks
    
*   **Cost Effective**: Reduces need for manual data labeling and categorization
    
*   **Scalable**: Handles from dozens to thousands of documents effortlessly
    

####  For Decision Makers

*   **Data-Driven Decisions**: Structured insights from previously unstructured data
    
*   **Competitive Advantage**: Faster response to market trends and customer needs
    
*   **Resource Optimization**: Frees up expert staff from manual categorization tasks
    
*   **Continuous Improvement**: Adaptable system that improves with your data
    

### Real-World Analogies

#### The Smart Librarian

TNT-LLM acts like a highly intelligent librarian who can:

*   Read all your documents quickly
    
*   Identify natural themes and topics
    
*   Create a custom organization system
    
*   Place each document in the right category
    
*   Explain why each document belongs where it does
    

#### The Expert Consultant

Think of TNT-LLM as a consultant who:

*   Understands your specific business context
    
*   Works at computer speed with human-like understanding
    
*   Provides consistent, unbiased categorization
    
*   Scales to handle any volume of work
    

### Installation & Setup
------------------------

### Prerequisites

*   Python 3.8 or higher
    
*   Groq API account ([sign up here](https://console.groq.com/))
    
*   500MB free disk space
    
*   Internet connection for API access
    

### Step-by-Step Installation

#### 1\. Clone or Download the Project

```bash
# If using Git
git clone (https://github.com/MungaiMwangi001/tnt-llm)
cd tnt-llm-app

# Or download and extract the ZIP file manually
```


#### 2\. Create Virtual Environment (Recommended)

```bash
# On Windows  
python -m venv venv  
venv\Scripts\activate  
# On macOS/Linux 
 python3 -m venv venv 
 source venv/bin/activate   
```

#### 3\. Install Dependencies

```bash

   pip install -r requirements.txt   `
```
#### 4\. Set Up Environment Variables

Create a .env file in the project root:

env
```bash
   GROQ_API_KEY=your_groq_api_key_here   

   ```

#### 5\. Run the Application

```bash
   streamlit run app.py   
   ```

The application will open in your default web browser at http://localhost:8501

### Quick Start (5-minute Setup)

1.  **Get Groq API Key**:
    
    *   Visit [Groq Console](https://console.groq.com/)
        
    *   Sign up for free account
        
    *   Generate API key from dashboard
        
2.  **Run Application**
```bash
# Download requirements.txt and project files
pip install -r requirements.txt
streamlit run app.py
 ```
3.  **Configure**:
    
    *   Enter API key in sidebar
        
    *   Select "Use Sample Data"
        
    *   Click "Start Taxonomy Generation"
        

### Requirements
---------------

### requirements.txt

```txt
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
langchain>=0.0.350
langchain-groq>=0.1.0
plotly>=5.15.0
scikit-learn>=1.3.0
python-dotenv>=1.0.0
typing-extensions>=4.0.0
```

### Dependency Details

| Package             | Version     | Purpose                          |
|----------------------|-------------|----------------------------------|
| **streamlit**        | ≥ 1.28.0    | Web application framework        |
| **pandas**           | ≥ 2.0.0     | Data manipulation and analysis   |
| **numpy**            | ≥ 1.24.0    | Numerical computing              |
| **langchain**        | ≥ 0.0.350   | LLM orchestration framework      |
| **langchain-groq**   | ≥ 0.1.0     | Groq API integration             |
| **plotly**           | ≥ 5.15.0    | Interactive visualizations       |
| **scikit-learn**     | ≥ 1.3.0     | Machine learning utilities       |
| **python-dotenv**    | ≥ 1.0.0     | Environment variable management  |
| **typing-extensions**| ≥ 4.0.0     | Type hint support                |


###  Usage
--------

### Basic Workflow

1.  **Configure Settings** (Sidebar)
    
    *   Enter Groq API key
        
    *   Select model (Llama, Mixtral, Gemma)
        
    *   Adjust processing parameters
        
2.  **Load Data**
    
    *   Use sample dataset for testing
        
    *   Or upload your own CSV/JSON files
        
    *   CSV files require 'text' column
        
3.  **Generate Taxonomy**
    
    *   Click "Start Taxonomy Generation"
        
    *   Monitor progress through 4 stages
        
    *   View generated taxonomy categories
        
4.  **Analyze Results**
    
    *   Browse classified documents
        
    *   View category distributions
        
    *   Download results for further analysis
        

### Advanced Features

#### Custom Data Upload

**Supported Formats**:

*   CSV files with 'text' column
    
*   JSON files with text content arrays
    
*   Maximum file size: 200MB
    

**Data Preparation Tips**:

*   Clean and normalize text data
    
*   Remove sensitive information
    
*   Ensure consistent encoding (UTF-8)
    

#### Parameter Tuning

**Batch Size** (2-20 documents):

*   Smaller: More API calls, higher accuracy
    
*   Larger: Faster processing, potential rate limits
    

**Max Clusters** (5-30 categories):

*   Smaller: Broader, more general categories
    
*   Larger: More specific, detailed taxonomy
    

#### Model Selection

### Model Comparison

| Model                   | Speed     | Accuracy  | Use Case                                |
|--------------------------|-----------|-----------|------------------------------------------|
| **llama-3.1-8b-instant** | ⚡⚡⚡     | 🎯🎯       | General purpose, fast processing         |
| **mixtral-8x7b-32768**   | ⚡⚡       | 🎯🎯🎯     | Complex analysis, higher accuracy        |
| **gemma-7b-it**          | ⚡⚡⚡     | 🎯🎯       | Balanced performance                     |


### Configuration
----------------

### Environment Variables

env
```bash
# Required
GROQ_API_KEY=your_api_key_here

# Optional
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
```


### Application Settings

Accessible via sidebar:

*   **Model Selection**: Choose between different LLM models
    
*   **Batch Size**: Control processing batch size (2-20)
    
*   **Max Clusters**: Limit taxonomy categories (5-30)
    
*   **Sample Data**: Toggle between sample and custom data
    

### Performance Optimization

**For Large Datasets**:

*   Start with smaller batch sizes
    
*   Use faster model (llama-3.1-8b-instant)
    
*   Process in multiple sessions if needed
    

**For Complex Analysis**:

*   Use Mixtral model for better understanding
    
*   Increase max clusters for detailed taxonomy
    
*   Allow longer processing time
    

### Deployment
-------------

### Local Deployment

```bash
  streamlit run app.py   

```

### Cloud Deployment Options

#### Streamlit Cloud

1.  Push code to GitHub repository
    
2.  Connect repository to Streamlit Cloud
    
3.  Set environment variables in cloud dashboard
    
4.  Deploy automatically
    

#### Docker Deployment

```dockerfile

  FROM python:3.9-slim  WORKDIR /app  COPY requirements.txt .
  
  RUN pip install -r requirements.txt 
  
  COPY . . 
   
  EXPOSE 8501  
   
  CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]   

```

### Troubleshooting
------------------

### Common Issues

**API Rate Limits**:

*   Symptom: Processing stops with timeout errors
    
*   Solution: Reduce batch size, wait between retries
    

**Memory Issues**:

*   Symptom: Application becomes slow with large datasets
    
*   Solution: Process smaller batches, restart application
    

**Model Not Initialized**:

*   Symptom: Error messages about model configuration
    
*   Solution: Check API key, verify internet connection
    

### Getting Help

1.  **Check Logs**: View Streamlit logs in terminal
    
2.  **Verify API Key**: Ensure Groq API key is valid
    
3.  **Test Connection**: Verify internet connectivity
    
4.  **Reduce Scale**: Try with smaller dataset first
    

### Future Enhancements
----------------------

### Planned Features

*   Multi-language support
    
*   Advanced visualization dashboard
    
*   Custom prompt engineering interface
    
*   Batch processing for very large datasets
    
*   Integration with cloud storage services
    
*   Collaborative taxonomy editing
    
*   API endpoints for programmatic access
    

### Extension Possibilities

*   Real-time streaming classification
    
*   Mobile application interface
    
*   Enterprise SSO integration
    
*   Advanced analytics and reporting
    
*   Custom model fine-tuning interface
    

### Contributing
---------------

We welcome contributions from the community! Areas for contribution:

*   New data visualization features
    
*   Additional model integrations
    
*   Performance optimizations
    
*   Documentation improvements
    
*   Bug fixes and testing
    

### License
----------

This project is licensed under the MIT License - see the LICENSE file for details.

###  Acknowledgments
------------------

*   Built with [Streamlit](https://streamlit.io/)
    
*   LLM services provided by [Groq](https://groq.com/)
    
*   Framework based on [LangChain](https://www.langchain.com/)
    
*   Visualization powered by [Plotly](https://plotly.com/)
    

**TNT-LLM**: Making advanced text classification accessible to everyone, from individual researchers to enterprise organizations.