import plotly.express as px
import pandas as pd
from typing import List
from core.models import Doc

def create_category_distribution(documents: List[Doc]):
    """Create category distribution pie chart"""
    category_counts = pd.Series([doc.get('category', 'Uncategorized') for doc in documents]).value_counts()
    
    return px.pie(
        values=category_counts.values,
        names=category_counts.index,
        title="Document Category Distribution"
    )