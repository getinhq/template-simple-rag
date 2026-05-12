# pyrefly: ignore [missing-import]
import chromadb

class SimpleRAG:
    def __init__(self):
        # Initialize an in-memory ChromaDB client
        self.chroma_client = chromadb.Client()
        # Create a collection (this uses the default sentence-transformers embedding function under the hood)
        self.collection = self.chroma_client.create_collection(name="documents")

    def load_and_chunk(self, text: str, chunk_size: int = 50) -> list[str]:
        """
        Takes a long string of text and splits it into smaller chunks.
        Return a list of string chunks, where no chunk exceeds `chunk_size` characters.
        """
        # TODO: Implement basic chunking logic
        pass

    def index_documents(self, chunks: list[str]):
        """
        Adds the chunks to the ChromaDB collection.
        Hint: Use self.collection.add(documents=[...], ids=[...])
        You must generate a list of unique string IDs for the `ids` parameter.
        """
        # TODO: Implement document ingestion
        pass

    def retrieve(self, query: str, top_k: int = 2) -> list[str]:
        """
        Queries the ChromaDB collection for the `top_k` most relevant chunks.
        Hint: Use self.collection.query(query_texts=[query], n_results=top_k)
        Returns the list of retrieved string documents.
        """
        # TODO: Implement retrieval
        pass
