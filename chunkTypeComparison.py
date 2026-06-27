
from code.src.documents_loader import loadDocumentsWithLangChainModel
from code.src.chunker import DocumentChunker  # Updated import
from langchain.chains.question_answering import load_qa_chain
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os


if __name__ == "__main__":
    load_dotenv()  # Load environment variables

    # Step 1: Load documents
    docs = loadDocumentsWithLangChainModel("code/src/data")

    # Step 2: Chunk using both methods via the class
    fixed_chunker = DocumentChunker(method="fixed", chunk_size=5000, chunk_overlap=200)
    semantic_chunker = DocumentChunker(method="semantic", chunk_size=500, chunk_overlap=50)

    fixed_chunks = fixed_chunker.chunk(docs)
    semantic_chunks = semantic_chunker.chunk(docs)

    # Step 3: Define your question or summarization prompt
    question = "Summarize the main points of this document."

    # Step 4: Set up the LLM and QA chain
    llm = ChatGroq(
        groq_api_key=os.getenv("groq_api_key"),
        model_name="llama-3.1-8b-instant"
    )
    qa_chain = load_qa_chain(llm, chain_type="map_reduce")

    # Step 5: Run QA/Summarization on both chunk sets
    fixed_summary = qa_chain.run(input_documents=fixed_chunks, question=question)
    semantic_summary = qa_chain.run(input_documents=semantic_chunks[:5], question=question)

    # Step 6: Print and compare results
    print("\n=== Fixed Chunking Summary ===\n")
    print(fixed_summary)

    print("\n=== Semantic Chunking Summary ===\n")
    print(semantic_summary)
