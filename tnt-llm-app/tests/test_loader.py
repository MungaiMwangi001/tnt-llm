import pytest
from unittest.mock import Mock, patch
from data.loader import load_huggingface_data, get_dataset_info

class TestHuggingFaceLoader:
    
    @patch('data.loader.load_dataset')
    def test_load_huggingface_data_success(self, mock_load_dataset):
        """Test successful loading of Hugging Face dataset"""
        # Mock dataset response
        mock_dataset = Mock()
        mock_dataset.column_names = ['text', 'title', 'category']
        mock_dataset.features = {'text': Mock(dtype='string'), 'title': Mock(dtype='string')}
        mock_dataset.__iter__ = Mock(return_value=iter([
            {'text': 'First article', 'title': 'Title 1', 'category': 'tech'},
            {'text': 'Second article', 'title': 'Title 2', 'category': 'sports'}
        ]))
        mock_dataset.__len__ = Mock(return_value=2)
        mock_dataset.select = Mock(return_value=mock_dataset)
        
        mock_load_dataset.return_value = mock_dataset
        
        documents = load_huggingface_data(sample_size=2)
        
        assert len(documents) == 2
        assert documents[0]['content'] == 'First article'
        assert documents[0]['title'] == 'Title 1'
        assert documents[0]['original_category'] == 'tech'
    
    @patch('data.loader.load_dataset')
    def test_load_huggingface_data_fallback(self, mock_load_dataset):
        """Test fallback when Hugging Face loading fails"""
        mock_load_dataset.side_effect = Exception("Network error")
        
        documents = load_huggingface_data()
        
        # Should fall back to sample data
        assert len(documents) > 0
        assert all('content' in doc for doc in documents)
    
    def test_get_dataset_info(self, sample_documents):
        """Test dataset information extraction"""
        info = get_dataset_info(sample_documents)
        
        assert info['total_documents'] == 2
        assert 'average_content_length' in info
        assert 'sample_content' in info
        assert isinstance(info['additional_fields'], list)