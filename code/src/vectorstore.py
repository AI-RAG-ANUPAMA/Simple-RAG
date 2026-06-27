
from langchain.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from langchain.schema import Document
from typing import List

class VectorStoreManager:
    def __init__(self, embedding_model: Embeddings):
        """
        Initializes the vector store manager with the given embedding model.
        """
        self.embedding_model = embedding_model
        self.vectorstore = None

    def create_vectorstore(self, documents: List[Document]):
        """
        Creates a FAISS vector store from the given documents.
        """
        self.vectorstore = FAISS.from_documents(documents, self.embedding_model)

    def query(self, query: str, top_k: int = 5):
        """
        Queries the vector store for relevant documents.
        """
        if not self.vectorstore:
            raise ValueError("Vector store is not initialized.")
        return self.vectorstore.similarity_search(query, k=top_k)

    def get_vectorstore(self):
        """
        Returns the FAISS vector store instance.
        """
        return self.vectorstore
