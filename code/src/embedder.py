
import hashlib
import os
import numpy as np
import pickle
from typing import List, Optional
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
import faiss
from langchain.embeddings import CohereEmbeddings, VoyageEmbeddings
from langchain.schema import Document
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain_community.docstore.in_memory import InMemoryDocstore
try:
    # optional dependency; only required when using the sentence_transformers provider
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

class Embedder:
    def __init__(self, provider: str = "openai", model_name: str = None, user_agent: str = "my-rag-app/1.0",cache_enabled: bool = True, openai_api_key: Optional[str] = None, 
            cohere_api_key: Optional[str] = None, voyage_api_key: Optional[str] = None):
        """
        Initializes the embedding manager.

        Parameters:
        - provider: 'openai'
        - model_name: specific model name for the provider
        - cache_enabled: whether to use caching to avoid redundant API calls
        - openai_api_key: optional API key, otherwise loaded from .env
        """
        load_dotenv()
        self.provider = provider
        self.model_name = model_name or "text-embedding-3-small"
        self.cache_enabled = cache_enabled
        self.cache = {}
        self.vectorstore = None
        self.token_usage = 0
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        # prefer explicit param, then environment variables (use common uppercase names)
        self.cohere_api_key = cohere_api_key or os.getenv("COHERE_API_KEY")
        self.voyage_api_key = voyage_api_key or os.getenv("VOYAGE_API_KEY")
        self.user_agent = user_agent
        self.embedding_model = self._initialize_model()
        

    def _initialize_model(self):        
        if self.provider == "openai":
            return OpenAIEmbeddings(model=self.model_name, openai_api_key=self.openai_api_key)
        elif self.provider == "cohere":
            return CohereEmbeddings(model=self.model_name, cohere_api_key=self.cohere_api_key,user_agent=self.user_agent)
        elif self.provider == "voyage":
            return VoyageEmbeddings(model=self.model_name, voyage_api_key=self.voyage_api_key)
        elif self.provider == "sentence_transformers" or self.provider == "sbert":
            if SentenceTransformer is None:
                raise ImportError("sentence_transformers is not installed. Install with `pip install sentence-transformers` to use this provider.")

            # Load a local sentence-transformers model and wrap it so it exposes embed_query
            model = SentenceTransformer(self.model_name or "all-MiniLM-L6-v2")

            class _STWrapper:
                """Thin wrapper so the rest of the code can call `.embed_query(text)` and
                LangChain's FAISS can use the model as an embedding_function.

                Methods:
                - embed_query(text) -> 1D numpy float32 vector
                - embed_documents(list_of_texts) -> 2D numpy float32 array
                - __call__(text_or_list) -> numpy array (for compatibility)
                """
                def __init__(self, model: SentenceTransformer):
                    self._m = model

                def embed_query(self, text: str):
                    emb = self._m.encode(text, convert_to_numpy=True)
                    return np.asarray(emb, dtype="float32")

                def embed_documents(self, texts: List[str]):
                    embs = self._m.encode(texts, convert_to_numpy=True)
                    return np.asarray(embs, dtype="float32")

                def __call__(self, texts):
                    # LangChain sometimes expects a callable that accepts a list
                    if isinstance(texts, (list, tuple)):
                        return self.embed_documents(texts)
                    return self.embed_query(texts)

            return _STWrapper(model)
        else:
            raise ValueError("Unsupported provider.")


    def _get_cached_embedding(self, text: str):
        key = hashlib.md5(text.encode()).hexdigest()
        if self.cache_enabled and key in self.cache:
            return self.cache[key]
        # Some embedding backends are callable or have embed_query; handle both
        if hasattr(self.embedding_model, "embed_query"):
            embedding = self.embedding_model.embed_query(text)
        else:
            # Allow embedding_model to be a callable that accepts a string
            embedding = self.embedding_model(text)
        if self.cache_enabled:
            self.cache[key] = embedding
        self.token_usage += len(text) / 4
        return embedding

    def embed_documents(self, documents: List[Document], index_type: str = "flat", custom_index: Optional[faiss.Index] = None):
        if not documents:
            raise ValueError("No documents provided for embedding.")

        sample_text = documents[0].page_content
        sample_embedding = self._get_cached_embedding(sample_text)
        dim = len(sample_embedding)
        print(f"Embedding dimension: {dim}")

        if custom_index:
            index = custom_index
        else:
            if index_type == "flat":
                index = faiss.IndexFlatL2(dim)
            elif index_type == "hnsw":
                index = faiss.IndexHNSWFlat(dim, 32)
            elif index_type == "ivf":
                quantizer = faiss.IndexFlatL2(dim)
                index = faiss.IndexIVFFlat(quantizer, dim, 100)
                embeddings = np.array([self._get_cached_embedding(doc.page_content) for doc in documents]).astype("float32")
                index.train(embeddings)
            else:
                raise ValueError("Unsupported index type. Choose from 'flat', 'hnsw', 'ivf'.")

        self.vectorstore = FAISS(
            embedding_function=self.embedding_model,
            index=index,
            docstore=InMemoryDocstore(),
            index_to_docstore_id={}
        )
        self.vectorstore.add_documents(documents)

        if self.provider in ("sentence_transformers", "sbert"):
            cost_per_1k_tokens = 0.0
        else:
            cost_per_1k_tokens = 0.00002 if self.model_name and "small" in self.model_name else 0.00013
        estimated_cost = (self.token_usage / 1000) * cost_per_1k_tokens
        print(f"Estimated tokens: {int(self.token_usage)}, Estimated cost: ${estimated_cost:.6f}")

    def get_vectorstore(self):
        if not self.vectorstore:
            raise ValueError("Vector store is not initialized. Run embed_documents first.")
        return self.vectorstore

    def save_vectorstore(self, path: str):
        if not self.vectorstore:
            raise ValueError("Vector store is not initialized.")
        self.vectorstore.save_local(path)
        print(f"Vector store saved at {path}")

    def load_vectorstore(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"No FAISS index found at {path}")
        self.vectorstore = FAISS.load_local(path, self.embedding_model)
        print(f"Vector store loaded from {path}")

    def simple_similarity_search(self, query: str, documents: List[Document], top_k: int = 5):
        query_vec = self._get_cached_embedding(query)
        doc_vecs = [self._get_cached_embedding(doc.page_content) for doc in documents]
        similarities = cosine_similarity([query_vec], doc_vecs)[0]
        ranked = sorted(zip(documents, similarities), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def save_cache(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump(self.cache, f)
        print(f"Cache saved to {path}")

    def load_cache(self, path: str):
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.cache = pickle.load(f)
            print(f"Cache loaded from {path}")

    def use_vector_db(self, db_type: str):
        raise NotImplementedError(f"Vector DB '{db_type}' integration is not yet implemented.")
