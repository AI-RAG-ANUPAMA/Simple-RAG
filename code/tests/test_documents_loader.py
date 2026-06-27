import sys
import tempfile
import json
import unittest

from langchain.schema import Document
import os

# Ensure the repository root is on sys.path so `import code.src...` works when
# the test is executed directly from the tests folder or the file itself.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from code.src.documents_loader import loadDocumentsWithLangChainModel
    
def test_load_jsonl_creates_documents(tmp_path):
    data = {"id": "a1", "url": "http://x", "title": "T", "article_type": "news", "contents": "Hello world"}
    file = tmp_path / "sample.jsonl"
    file.write_text(json.dumps(data) + "\n", encoding="utf-8")

    docs = loadDocumentsWithLangChainModel(str(tmp_path))
    assert isinstance(docs, list)
    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.page_content == "Hello world"
    assert doc.metadata.get("article_id") == "a1"
    
    
if __name__ == "__main__":
    unittest.main()

