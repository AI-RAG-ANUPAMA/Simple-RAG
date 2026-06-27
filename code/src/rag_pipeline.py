
from time import time
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
import json
import csv
from dotenv import load_dotenv
import os

class RAGPipeline:
    def __init__(self, retriever, groq_api_key: str):
        self.retriever = retriever
        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="llama-3.1-8b-instant"
        )
        load_dotenv()

        
    def generate_answer(self, query: str, top_k: int = 5) -> dict:
        # Retrieve relevant documents
        docs_with_scores = self.retriever.retrieve(query, top_k=top_k)
        threshold = float(os.getenv("RAG_SCORE_THRESHOLD")) 
        filtered_docs = [doc for doc, score in docs_with_scores if score > threshold]
        # Extract article IDs
        article_ids = [doc.metadata.get("article_id", "N/A") for doc in filtered_docs]
        print(docs_with_scores)
        # Format context with metadata for the LLM
        formatted_context = "\n\n".join(
            f"Title: {doc.metadata.get('title', 'N/A')}\n"
            f"URL: {doc.metadata.get('url', 'N/A')}\n"
            f"Type: {doc.metadata.get('article_type', 'N/A')}\n"
            f"Article_ID: {doc.metadata.get('article_id', 'N/A')}\n"
            f"Content: {doc.page_content}"
            for doc in filtered_docs
        )

        # Debug print
        # print(formatted_context)

        # Create prompt - instruct the model not to repeat the question and to return a concise answer
        if not formatted_context.strip():
            # No context available
            prompt = f"""You are an assistant that answers questions using provided context. Do NOT repeat the question in your response. If the context does not contain relevant information, reply with exactly: "No relevant1 information found in the provided context." Do not add anything else.

            Context:
            {formatted_context}

            Provide a concise, direct answer to the user's query: {query}"""
        else:
            prompt = f"""You are an assistant that answers questions using provided context. Do NOT repeat the question in your response.
            summarize the answer  based on the {formatted_context} or {query}
            If the context does not contain relevant information, reply with exactly: "No relevant information found in the provided context." Do not add anything else.
        
        Context:
        {formatted_context}

        Answer the query: {query}"""

        # Invoke LLM
        response = self.llm.invoke(prompt)

        # Return both the answer and the metadata
        return {
            "question": query,
            "answer": response.content,
            "article_ids": list(dict.fromkeys(article_ids))
        }
        
    
   
    def process_questions(self,input_csv_path: str, output_json_path: str):
        results = []

        with open(input_csv_path, mode="r", newline='', encoding="utf-8") as infile:
            reader = csv.DictReader(infile)
            for row in reader:
                question_id = int(row["question_id"])
                question = row["question"]
                response = self.generate_answer(question, top_k=2)
                results.append({
                    "question_id": question_id,
                    "question": question,
                    "answer": response["answer"],
                    "article_ids": response["article_ids"]
                })
                 #print(results)
   
            with open(output_json_path, mode="w", encoding="utf-8") as outfile:
                json.dump(results, outfile, indent=2, ensure_ascii=False)


    
