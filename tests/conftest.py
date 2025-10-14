import pytest
import json
import numpy as np
from pathlib import Path
import torch

@pytest.fixture
def mock_sentence_transformer(mocker):
    """
    Fixture to mock the SentenceTransformer class.
    This avoids the need to download and load a real model during tests.
    This is a factory fixture that allows the test to specify the module to patch.
    """
    def _mock_factory(module_name_to_patch):
        mock_model = mocker.MagicMock()

        # The encode method should return a numpy array of a specific shape
        def mock_encode(texts, batch_size=32, show_progress_bar=False, convert_to_tensor=False):
            embedding_dim = 384
            # Handle both single string and list of strings
            num_texts = len(texts) if isinstance(texts, list) else 1
            embeddings = np.random.rand(num_texts, embedding_dim).astype('float32')
            if convert_to_tensor:
                return torch.from_numpy(embeddings)
            return embeddings

        mock_model.encode.side_effect = mock_encode
        mock_model.device = 'cpu'

        # Mock the SentenceTransformer constructor in the specified module
        mock_constructor = mocker.patch(f'{module_name_to_patch}.SentenceTransformer', return_value=mock_model)

        return mock_constructor

    return _mock_factory

@pytest.fixture
def temp_corpus_chunks_file(tmp_path):
    """
    Fixture to create a temporary corpus_chunks.json file for testing.
    """
    data = [
        {"source": "doc1.txt", "chunk_id": 1, "text": "This is the first chunk."},
        {"source": "doc1.txt", "chunk_id": 2, "text": "This is the second chunk."},
        {"source": "doc2.txt", "chunk_id": 1, "text": "This is a chunk from another document."}
    ]
    file_path = tmp_path / "corpus_chunks.json"
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return file_path

@pytest.fixture
def temp_corpus_with_embeddings_file(tmp_path):
    """
    Fixture to create a temporary corpus_with_embeddings.json file for testing.
    """
    data = [
        {"source": "doc1.txt", "chunk_id": 1, "text": "This is the first chunk.", "embedding": list(np.random.rand(384))},
        {"source": "doc1.txt", "chunk_id": 2, "text": "This is the second chunk.", "embedding": list(np.random.rand(384))},
        {"source": "doc2.txt", "chunk_id": 1, "text": "This is a chunk from another document.", "embedding": list(np.random.rand(384))}
    ]
    file_path = tmp_path / "corpus_with_embeddings.json"
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return file_path