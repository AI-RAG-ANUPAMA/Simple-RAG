import unittest
import sys
import os


from dotenv import load_dotenv

# Ensure the repository root is on sys.path so `import code.src...` works when
# the test is executed directly from the tests folder or the file itself.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from code.src.rag_pipeline import RAGPipeline
from langchain_core.documents import Document

# Load environment variables
load_dotenv()


class MockRetriever:
    def retrieve(self, query, top_k=5):
        doc = Document(page_content="Testing code is hard. Consider edge cases.", metadata={
            "title": "Testing Guide",
            "url": "http://example.com/testing",
            "article_id": "123",
            "article_type": "guide"
        })
        score = 0.95
        return [(doc, score)]  # Return as tuple


class TestRAGPipeline(unittest.TestCase):
    def test_generate_answer(self):
        # Provide an explicit threshold so test doesn't rely on environment defaults
        rag = RAGPipeline(retriever=MockRetriever(), groq_api_key=os.getenv('groq_api_key'))
        result = rag.generate_answer("how to test code", top_k=1)
        self.assertIn("answer", result)
        
        self.assertEqual(result["question"], "how to test code")
        self.assertEqual(result["article_ids"], ["123"])

if __name__ == "__main__":
    unittest.main()