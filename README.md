# 🚀 RAG-Powered Q&A Application

## 📌 Table of Contents
- [Introduction](#introduction)
- [Demo](#demo)
- [Inspiration](#inspiration)
- [What It Does](#what-it-does)
- [How We Built It](#how-we-built-it)
- [Challenges We Faced](#challenges-we-faced)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Team](#team)  

---

## 🎯 Introduction
In highly regulated industries like banking, fast and accurate access to institutional knowledge is critical. This hackathon empowers participants to build intelligent Retrieval-Augmented Generation (RAG) systems that overcome the limitations of traditional search. By mastering retrieval engineering and production-grade design, teams will create solutions that deliver precise, trustworthy answers grounded in official documentation.

## 🎥 Demo
🔗 [Live Demo](#) (if applicable)  
📹 [Video Demo](#) (if applicable)  
🖼️ Screenshots:


![alt text](image.png)

## 💡 Inspiration
RAG helps us find the right answers from the right sources—quickly and reliably. It’s a smarter way to search, built for real-world needs.

## ⚙️ What It Does
Smart Search
Instead of just matching keywords, the system understands the meaning behind questions and finds the most relevant answers.


Trusted Sources
Answers are always based on official documents like policies, manuals, and guidelines—so they’re reliable and compliant.


Fast and Accurate
Employees get quick responses that are both correct and grounded in real data, even for complex or multi-step questions.



## 🛠️ How We Built It
This project is a Python-based Retrieval-Augmented Generation (RAG) application that combines open-source NLP libraries, vector search, and lightweight web UI tooling.

Key technologies and tools used:

- Python 3 (project language)
- LangChain and related integrations (prompting, chains and utilities)
- LangChain Groq/ChatGroq integration for LLM access (via `langchain-groq`)
- Embedding libraries: `sentence-transformers`, `cohere` (optional provider)
- Vector stores and search: FAISS (`faiss-cpu`) and ChromaDB (`chromadb`) via LangChain
- Json loading and parsing: 
- Tokenization and model utilities: `tiktoken`, `numpy`, `scikit-learn`
- Environment and config: `python-dotenv`
- Web UI: Streamlit (`streamlit`) for a minimal interactive interface (see `code/src/ui/app.py`)
- Other helpers: `pandas`, `jq`, `openai` (optional OpenAI integrations), `langchain-community`, `langchain-openai`

The codebase is organized under `code/src` with modules for document loading, chunking, embedding, vectorstore/retriever, and an orchestration pipeline (`rag_pipeline.py`). A simple Streamlit app in `code/src/ui/app.py` demonstrates running the pipeline end-to-end.

## 🚧 Challenges We Faced
Describe the major technical or non-technical challenges your team encountered.

## 🏃 How to Run
1. Clone the repository  
   ```sh
   git clone https://github.com/your-repo.git
   ```
2. Install dependencies  
   ```sh
   npm install  # or pip install -r requirements.txt (for Python)
   ```



-

## 👥 Team
- **Your Name** - [GitHub](#) | [LinkedIn](#)
- **Teammate 2** - [GitHub](#) | [LinkedIn](#)
