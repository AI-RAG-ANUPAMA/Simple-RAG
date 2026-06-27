
from typing import List
from langchain.schema import Document
from langchain.vectorstores import FAISS

class Retriever:
    def __init__(self, vectorstore: FAISS):
        self.vectorstore = vectorstore

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        return self.vectorstore.similarity_search_with_score(query, k=top_k)

 
