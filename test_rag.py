# pyrefly: ignore [missing-import]
import pytest
from rag import SimpleRAG

@pytest.fixture
def rag_system():
    return SimpleRAG()

def test_chunking(rag_system):
    text = "The quick brown fox jumps over the lazy dog. " * 10
    chunks = rag_system.load_and_chunk(text, chunk_size=50)
    
    assert chunks is not None, "load_and_chunk must return a list"
    assert len(chunks) > 1, "Text should be split into multiple chunks"
    assert all(isinstance(c, str) for c in chunks), "Chunks must be strings"
    assert all(len(c) <= 50 for c in chunks), "Chunks should not exceed chunk_size"

def test_indexing_and_retrieval(rag_system):
    chunks = [
        "The capital of France is Paris.",
        "Python is a popular programming language.",
        "The Eiffel Tower is located in Paris.",
        "The mitochondria is the powerhouse of the cell."
    ]
    
    # Ingest the documents
    rag_system.index_documents(chunks)
    
    # Query related to France/Paris
    results = rag_system.retrieve("What is the capital of France?", top_k=2)
    
    assert results is not None, "retrieve must return a list"
    assert len(results) == 2, f"Should return exactly top_k results, got {len(results)}"
    
    # Verify semantic search actually found the right facts
    assert "The capital of France is Paris." in results
    assert "The Eiffel Tower is located in Paris." in results
    
    # Query related to Biology
    bio_results = rag_system.retrieve("Cell biology facts", top_k=1)
    assert len(bio_results) == 1
    assert "The mitochondria is the powerhouse of the cell." in bio_results
