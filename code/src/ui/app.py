
import streamlit as st
import pandas as pd
import os
from dotenv import load_dotenv
from code.src.documents_loader import loadDocumentsWithLangChainModel
from code.src.chunker import DocumentChunker
from code.src.embedder import Embedder
from code.src.retriever import Retriever
from code.src.rag_pipeline import RAGPipeline

# python -m streamlit run code/src/ui/app.py   

load_dotenv()
st.title("RAG-Powered Q&A Application")

uploaded_file = st.file_uploader("Upload a CSV file with questions", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded questions:")
    st.dataframe(df)

    if st.button("Run RAG Pipeline"):
        with st.spinner("Processing..."):
            # Step 1: Load and chunk documents
            docs = loadDocumentsWithLangChainModel("code/src/data")
            chunker = DocumentChunker(method="semantic")
            chunks = chunker.chunk(docs)

            # Step 2: Embed documents
            provider = os.getenv("EMBEDDER_PROVIDER", "cohere")
            try:
                embedder = Embedder(
                provider="sentence_transformers",
                model_name="all-MiniLM-L6-v2",
                cache_enabled=True
                )
            except ImportError as e:
                st.error(f"Failed to initialize embedder for provider '{provider}': {e}")
                raise
            embedder.embed_documents(chunks, index_type="hnsw")

            # Step 3: Create retriever
            vectorstore = embedder.get_vectorstore()
            base_retriever = Retriever(vectorstore)

            # Step 4: Initialize RAG pipeline
            rag = RAGPipeline(retriever=base_retriever, groq_api_key=os.getenv("groq_api_key"))

            # Step 5: Process questions
            results = []
            for _, row in df.iterrows():
                response = rag.generate_answer(row["question"], top_k=2)
                results.append({
                    "question_id": row["question_id"],
                    "question": row["question"],
                    "answer": response["answer"],
                    "article_ids": response["article_ids"]
                })

            st.success("Processing complete!")
            st.write("Results:")
            for res in results:
                st.markdown(f"**Q{res['question_id']}:** {res['question']}")
                st.markdown(f"**Answer:** {res['answer']}")
                st.markdown(f"**Article IDs:** {', '.join(res['article_ids'])}")

            # Optional: Download results
            # import json
            # json_data = json.dumps(results, indent=2, ensure_ascii=False)
            # st.download_button("Download Results as JSON", data=json_data, file_name="results.json", mime="application/json")
