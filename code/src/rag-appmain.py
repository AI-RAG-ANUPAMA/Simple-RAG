
from dotenv import load_dotenv
import os
from documents_loader import loadDocumentsWithLangChainModel
from chunker import DocumentChunker
from embedder import Embedder
from retriever import Retriever
from rag_pipeline import RAGPipeline


# to run : python code/src/rag-appmain.py

# Load environment variables
load_dotenv()

# Step 1: Load and chunk documents 
docs = loadDocumentsWithLangChainModel("code/src/data")
chunker = DocumentChunker(method="semantic", chunk_size=500, chunk_overlap=200)
chunks = chunker.chunk(docs)

# Step 2: Embed documents using FAISS
embedder = Embedder(
    provider="sentence_transformers",
    model_name="all-MiniLM-L6-v2",
    cache_enabled=True
)
embedder.embed_documents(chunks, index_type="flat")

# Step 3: Create retriever from FAISS vectorstore
vectorstore = embedder.get_vectorstore()
base_retriever = Retriever(vectorstore)

# Step 4: Initialize RAG pipeline
rag = RAGPipeline(retriever=base_retriever, groq_api_key=os.getenv("groq_api_key"))

# Step 5: Ask a question - test purpose
# query = "How do I set up additional Google Workspace business emails?"
# answer = rag.generate_answer(query, top_k=2)

# print("\nAnswer:\n", answer)
rag.process_questions("code/src/data/questions.csv", "artifacts/results.json")


