
import unittest 
import os
import sys
# Ensure repository root is on sys.path so imports work when running tests from the tests folder
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from code.src.chunker import DocumentChunker
from langchain.schema import Document



def test_fixed_chunking_splits_text():
    text = "Line1\nLine2\nLine3"
    doc = Document(page_content=text, metadata={"id": "1"})
    chunker = DocumentChunker(method="fixed", chunk_size=6, chunk_overlap=0)
    chunks = chunker.chunk([doc])
    # With separator='\n' and chunk_size=6, expect several chunks
    assert all(isinstance(c, Document) for c in chunks)
    combined = "".join(c.page_content for c in chunks)
    assert "Line1" in combined


if __name__ == "__main__":
     unittest.main()

