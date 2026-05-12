# Build Your First RAG System

## Objective
Retrieval-Augmented Generation (RAG) is the foundational pattern for giving LLMs access to your private, real-time data. It prevents hallucinations by providing the AI with specific facts *before* it generates an answer.

In this challenge, you will build the "R" (Retrieval) pipeline using **ChromaDB**, an open-source vector database that can run locally in-memory.

## Instructions
1. Open `rag.py`.
2. Implement `load_and_chunk()`. It should take a long string and split it into a list of smaller strings (chunks) of maximum `chunk_size` characters. (A naive fixed-size character splitter is perfectly fine for this beginner challenge).
3. Implement `index_documents()`. It should ingest those string chunks into the local `ChromaDB` collection. (Hint: you will need to generate unique IDs for each chunk).
4. Implement `retrieve()`. It should query the collection and return the `top_k` most semantically similar chunks based on a user's query.
5. Run tests using `pytest` to verify your implementation.

*(Note: The actual LLM text-generation step is omitted here to allow testing without requiring paid OpenAI keys. We are purely grading your vector database logic).*

## Setup
```bash
pip install -r requirements.txt
```

## Running Tests
```bash
pytest test_rag.py
```
