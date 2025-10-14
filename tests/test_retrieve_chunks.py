import pytest
import torch
from unittest.mock import patch

# Import the functions to be tested
from retrieve_chunks import load_data_and_model, find_relevant_chunks

# Since the script uses global variables, we need to reset them for each test
@pytest.fixture(autouse=True)
def reset_globals(monkeypatch):
    """
    Reset global variables in retrieve_chunks before each test.
    """
    monkeypatch.setattr('retrieve_chunks.corpus_data', [])
    monkeypatch.setattr('retrieve_chunks.corpus_embeddings', None)
    monkeypatch.setattr('retrieve_chunks.model', None)

@pytest.fixture
def patch_retrieve_file_paths(monkeypatch, tmp_path):
    """
    Monkeypatches the embeddings file path for retrieve_chunks tests.
    """
    embeddings_path = tmp_path / "test_embeddings.json"
    monkeypatch.setattr('retrieve_chunks.EMBEDDINGS_JSON', embeddings_path)
    return embeddings_path

def test_load_data_and_model_success(
    mock_sentence_transformer, temp_corpus_with_embeddings_file, patch_retrieve_file_paths
):
    """
    Tests successful loading of data and the model.
    """
    mock_constructor = mock_sentence_transformer('retrieve_chunks')
    embeddings_path = patch_retrieve_file_paths
    temp_corpus_with_embeddings_file.rename(embeddings_path)

    # Run the loading function
    success = load_data_and_model()

    # Assertions
    assert success is True
    from retrieve_chunks import corpus_data, corpus_embeddings, model
    assert len(corpus_data) == 3
    assert isinstance(corpus_embeddings, torch.Tensor)
    assert corpus_embeddings.shape == (3, 384)
    mock_constructor.assert_called_once()
    assert model is not None

def test_load_data_and_model_file_not_found(patch_retrieve_file_paths, caplog):
    """
    Tests behavior when the embeddings file does not exist.
    """
    success = load_data_and_model()
    assert success is False
    assert "Embeddings file not found" in caplog.text

def test_find_relevant_chunks_success(
    mock_sentence_transformer, temp_corpus_with_embeddings_file, patch_retrieve_file_paths
):
    """
    Tests the core functionality of finding relevant chunks.
    """
    mock_sentence_transformer('retrieve_chunks')
    embeddings_path = patch_retrieve_file_paths
    temp_corpus_with_embeddings_file.rename(embeddings_path)

    # First, load the data
    load_data_and_model()

    # Mock the semantic_search utility function
    with patch('retrieve_chunks.util.semantic_search') as mock_search:
        # Configure the mock to return a predictable result
        mock_search.return_value = [[
            {'corpus_id': 1, 'score': 0.9},
            {'corpus_id': 0, 'score': 0.8}
        ]]

        # Run the search
        results = find_relevant_chunks("some query", top_n=2)

        # Assertions
        assert len(results) == 2
        assert results[0]['score'] == 0.9
        assert results[0]['chunk_id'] == 2 # From the temp file
        assert results[1]['text'] == "This is the first chunk."

        # Check that the model's encode was called for the query
        from retrieve_chunks import model
        model.encode.assert_called_once_with("some query", convert_to_tensor=True)

def test_find_relevant_chunks_no_data_loaded(caplog):
    """
    Tests that search fails gracefully if data hasn't been loaded.
    """
    results = find_relevant_chunks("some query")
    assert results == []
    assert "Corpus data, embeddings, or model not loaded" in caplog.text

def test_find_relevant_chunks_search_error(
    mock_sentence_transformer, temp_corpus_with_embeddings_file, patch_retrieve_file_paths, caplog
):
    """
    Tests graceful failure when semantic_search raises an exception.
    """
    mock_sentence_transformer('retrieve_chunks')
    embeddings_path = patch_retrieve_file_paths
    temp_corpus_with_embeddings_file.rename(embeddings_path)
    load_data_and_model()

    # Mock semantic_search to raise an error
    with patch('retrieve_chunks.util.semantic_search', side_effect=Exception("Search failed")):
        results = find_relevant_chunks("some query")
        assert results == []
        assert "Error during semantic search" in caplog.text