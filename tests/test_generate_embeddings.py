import json
from pathlib import Path
import pytest
import numpy as np
import torch

# Import the function to be tested
from generate_embeddings import generate_embeddings

# Since the script uses global-level constants for file paths,
# we need to use monkeypatch to change them during tests.
@pytest.fixture(autouse=True)
def patch_file_paths(monkeypatch, tmp_path):
    """
    Automatically monkeypatches the input and output file paths for each test.
    """
    input_path = tmp_path / "test_input.json"
    output_path = tmp_path / "test_output.json"
    monkeypatch.setattr('generate_embeddings.INPUT_JSON', input_path)
    monkeypatch.setattr('generate_embeddings.OUTPUT_JSON', output_path)
    return input_path, output_path

def test_generate_embeddings_success(
    mock_sentence_transformer, temp_corpus_chunks_file, patch_file_paths
):
    """
    Tests the successful generation of embeddings.
    """
    mock_constructor = mock_sentence_transformer('generate_embeddings')
    input_path, output_path = patch_file_paths

    # Use the fixture's temporary file as our input
    # The fixture creates the file, we just need to rename it to what our patch expects
    temp_corpus_chunks_file.rename(input_path)

    # Run the function
    generate_embeddings()

    # --- Assertions ---
    # 1. Check that the model was loaded
    mock_constructor.assert_called_once_with('all-MiniLM-L6-v2', device='cpu')

    # 2. Check that the encode method was called
    model_instance = mock_constructor.return_value
    model_instance.encode.assert_called_once()

    # 3. Check that the output file was created and is valid
    assert output_path.exists()
    with open(output_path, 'r') as f:
        output_data = json.load(f)

    # 4. Validate the output data structure
    assert isinstance(output_data, list)
    assert len(output_data) == 3 # Based on temp_corpus_chunks_file
    for item in output_data:
        assert 'embedding' in item
        assert isinstance(item['embedding'], list)
        assert len(item['embedding']) == 384 # Dimension for 'all-MiniLM-L6-v2'

def test_generate_embeddings_input_file_not_found(caplog, patch_file_paths):
    """
    Tests behavior when the input file does not exist.
    """
    _, output_path = patch_file_paths

    generate_embeddings()

    # Check that an error was logged
    assert "Input file not found" in caplog.text
    # Check that the output file was not created
    assert not output_path.exists()

def test_generate_embeddings_empty_input_file(patch_file_paths, caplog):
    """
    Tests behavior with an empty input file.
    """
    input_path, output_path = patch_file_paths

    # Create an empty JSON file
    with open(input_path, 'w') as f:
        json.dump([], f)

    generate_embeddings()

    assert "Input file contains no chunks" in caplog.text
    assert not output_path.exists()

def test_generate_embeddings_invalid_json(patch_file_paths, caplog):
    """
    Tests behavior with a malformed JSON file.
    """
    input_path, output_path = patch_file_paths

    # Create an invalid JSON file
    with open(input_path, 'w') as f:
        f.write("{'bad': json}")

    generate_embeddings()

    assert "Error decoding JSON" in caplog.text
    assert not output_path.exists()

def test_generate_embeddings_model_loading_failure(
    mocker, temp_corpus_chunks_file, patch_file_paths, caplog
):
    """
    Tests behavior when the SentenceTransformer model fails to load.
    """
    input_path, output_path = patch_file_paths
    temp_corpus_chunks_file.rename(input_path)

    # Mock the constructor to raise an error
    mocker.patch(
        'generate_embeddings.SentenceTransformer',
        side_effect=Exception("Model loading failed")
    )

    generate_embeddings()

    assert "Failed to load model" in caplog.text
    assert not output_path.exists()

def test_generate_embeddings_generation_failure(
    mock_sentence_transformer, temp_corpus_chunks_file, patch_file_paths, caplog
):
    """
    Tests behavior when the embedding generation process fails.
    """
    mock_constructor = mock_sentence_transformer('generate_embeddings')
    input_path, output_path = patch_file_paths
    temp_corpus_chunks_file.rename(input_path)

    # Configure the mock's encode method to raise an error
    model_instance = mock_constructor.return_value
    model_instance.encode.side_effect = Exception("Embedding generation error")

    generate_embeddings()

    assert "Error during embedding generation" in caplog.text
    assert not output_path.exists()