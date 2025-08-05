from dotenv import load_dotenv
import os
from langchain.vectorstores.base import VectorStoreRetriever
from typing import List, Tuple
from pydantic import Field
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from prompt import CUSTOM_PROMPT
import streamlit as st

LLM_MODEL = "meta-llama/llama-3.3-70b-instruct:free" # Default LLM used with OpenRouter

load_dotenv() # Load environment variables from .env

# ✅ FIXED: Moved vectorstore loading outside of class as a cached function
# ✅ This prevents issues with @st.cache_resource on instance methods
@st.cache_resource(show_spinner=False)
def load_vectorstore_cached(collection_name: str, database_path: str, embedding_model_name: str):
    """
    ✅ FIXED: Standalone function for loading vectorstore with proper caching.
    Load a Chroma vectorstore using the designated embedding model and path.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name,
        #model_kwargs={"device": "cuda"}, # Use GPU for speed [I used Nvidia RTX 4060 cuda 12.6] ✅ Keep commented for deployment
        encode_kwargs={"normalize_embeddings": True},
    )

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=database_path,
    )

# ✅ FIXED: Moved RAG chain building outside of class as a cached function
@st.cache_resource(show_spinner=False)
def build_rag_chain_cached(collection_name: str, database_path: str,
                          embedding_model_name: str, llm_model: str):
    """
    ✅ FIXED: Standalone function for building RAG chain with proper caching.
    Assembles the entire RAG workflow:
     - Loads vectors
     - Sets up retriever with thresholding
     - Sets up the chat LLM (via OpenRouter)
     - Connects everything with a custom prompt

    Returns:
        RetrievalQA: LangChain retrieval-augmented generation chain.
    """
    print("Setting up LLM with RAG pipeline...")
    vectorstore = load_vectorstore_cached(collection_name, database_path, embedding_model_name)

    # Use custom retriever to filter weak matches
    retriever = ThresholdRetriever(vectorstore=vectorstore, threshold=0.42)
    # Set up LLM, using model and credentials from .env
    llm = ChatOpenAI(
        model=llm_model,
        temperature=0.7, # Controls response randomness
        base_url="https://openrouter.ai/api/v1",
        api_key=st.secrets["OPENROUTER_API_KEY"],
    )

    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",                # "stuff" = simple context
        chain_type_kwargs={"prompt": CUSTOM_PROMPT},
        return_source_documents=True, # Also returns docs used for answer provenance
    )
    return rag_chain

class ThresholdRetriever(VectorStoreRetriever):
    """
    Custom retriever class that retrieves documents from the vector database
    only if their similarity score meets a minimum threshold.
    """
    threshold: float = Field(default=0.5)

    def _get_relevant_documents(self, query: str):
        """
        Perform vector similarity search with scores, keep documents above threshold.
        """
        docs_scores: List[Tuple] = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=7 # Retrieve top 7 results with their scores
        )
        return [document for document, score in docs_scores if score >= self.threshold]


class BuildRagChain:
    """
    Main RAG pipeline builder. Handles vectorstore loading, retriever configuration,
    and LLM+retrieval fusion via RetrievalQA for Q&A workflows.
    """

    def __init__(self, collection_name: str, database_path: str, embedding_model_name: str, llm_model= LLM_MODEL):
        self.collection_name = collection_name
        self.database_path = database_path
        self.embedding_model_name = embedding_model_name
        self.llm_model = llm_model

    # ✅ FIXED: Removed @st.cache_resource decorator and _self parameter
    def load_vectorstore(self):
        """
        Load a Chroma vectorstore using the designated embedding model and path.
        ✅ FIXED: Now calls the standalone cached function instead of doing work directly.
        """
        return load_vectorstore_cached(
            self.collection_name,
            self.database_path,
            self.embedding_model_name
        )

    # ✅ FIXED: Removed @st.cache_resource decorator and _self parameter
    def build_rag_chain(self):
        """
        Assembles the entire RAG workflow:
         - Loads vectors
         - Sets up retriever with thresholding
         - Sets up the chat LLM (via OpenRouter)
         - Connects everything with a custom prompt

        Returns:
            RetrievalQA: LangChain retrieval-augmented generation chain.
        ✅ FIXED: Now calls the standalone cached function instead of doing work directly.
        """
        return build_rag_chain_cached(
            self.collection_name,
            self.database_path,
            self.embedding_model_name,
            self.llm_model
        )
