
from typing import List, Literal
from langchain.schema import Document
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter

class DocumentChunker:
    def __init__(
        self,
        method: Literal["fixed", "semantic"] = "fixed",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.method = method
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = self._initialize_splitter()

    def _initialize_splitter(self):
        if self.method == "fixed":
            return CharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separator="\n"
            )
        elif self.method == "semantic":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
        else:
            raise ValueError("Invalid chunking method. Use 'fixed' or 'semantic'.")

    def chunk(self, documents: List[Document]) -> List[Document]:
        """
        Splits the given documents into chunks using the configured splitter,
        preserving original metadata for each chunk.
        """
        chunked_docs = []
        for doc in documents:
            chunks = self.splitter.split_text(doc.page_content)
            for chunk in chunks:
                chunked_docs.append(Document(page_content=chunk, metadata=doc.metadata.copy()))
        return chunked_docs
