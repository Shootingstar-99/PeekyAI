from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from langchain.schema import Document
import chromadb
from tqdm import tqdm
from datetime import datetime
import streamlit as st

# Constants for embedding model and database naming
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # takes 512 tokens at once for embedding
DB_PATH = "./peeky_database"  # Name of chromadb database path
BASE_COLLECTION_DATABASE_NAME = "PEEKY-DATABASE-"  # Base name for the collection in chromadb


# ITERATION_FILE_NAME = "dbnameiteration.txt"

# ✅ FIXED: Moved embedding creation outside of class as a cached function
# ✅ This prevents issues with @st.cache_resource on instance methods
@st.cache_data(show_spinner=False, max_entries=1)
def create_embeddings_cached(model_name: str, texts: List[str]):
    """
    ✅ FIXED: Standalone function for creating embeddings with proper caching.
    Generate embeddings for all chunks using the initialized model.
    Stores result in embeddings list and returns it.
    """
    print(f"Creating embeddings for {len(texts)} documents...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        # model_kwargs={'device': "cuda"}, # ✅ Keep commented for deployment compatibility
        encode_kwargs={'normalize_embeddings': True}
    )
    embeddings = embedding_model.embed_documents(texts)
    print("Embeddings created successfully")
    return embeddings


# ✅ FIXED: Moved database saving logic to standalone function
def save_to_chromadb_batched(texts: List[str], embeddings: List[List[float]],
                             chunks: List[Document], collection, batch_size: int = 5000):
    """
    ✅ FIXED: Standalone function for saving embeddings to ChromaDB in batches.

    Saves all embedded chunks into ChromaDB in batches.
    Each batch is assigned unique IDs and added to the persistent vector store
    under the initialized collection.
    """
    for i in tqdm(range(0, len(texts), batch_size), desc="Saving in database: "):
        batch_texts = texts[i: i + batch_size]
        batch_embeddings = embeddings[i: i + batch_size]
        batch_chunks = chunks[i: i + batch_size]
        batch_ids = [f"doc_{j}" for j in range(i, i + len(batch_texts))]

        # Add text, embeddings, and IDs to the Chroma collection
        collection.add(
            documents=batch_texts,
            embeddings=batch_embeddings,
            ids=batch_ids
        )


class EmbedChunksAndStoreInChromaDB:
    """
    Handles embedding of document text chunks and storage of their embeddings
    (along with text) in a persistent ChromaDB vector database.
    """

    def __init__(self, chunks: List[Document], embedding_model=EMBEDDING_MODEL):
        # ✅ FIXED: Store embedding model name instead of initializing model here
        self.embedding_model_name = embedding_model
        self.chunks = chunks  # List of Document objects to process
        self.texts = [doc.page_content for doc in chunks]  # Extract page contents for embedding
        self.embeddings = None  # Placeholder for computed embeddings
        # ✅ FIXED: Removed automatic embedding creation from __init__ to allow explicit control
        self.database_name = ""
        now = datetime.now()
        self.datetimeformatted = now.strftime("%H%M%S%d%m%y")
        self.get_database_name()
        self.batch_size = 5000  # ChromaDB has an upper limit of 5641 entries at one time, so we create batches
        self.db_path = DB_PATH
        self.chroma_client = chromadb.PersistentClient(path=DB_PATH)
        self.collection = self.chroma_client.get_or_create_collection(self.database_name)

    # ✅ FIXED: Removed @st.cache_resource decorator and _self parameter
    def create_embeddings(self):
        """
        Generate embeddings for all chunks using the cached function.
        ✅ FIXED: Now calls the standalone cached function instead of doing work directly.
        """
        self.embeddings = create_embeddings_cached(self.embedding_model_name, self.texts)

    def get_database_name(self):
        """
        Reads the current collection iteration from file, increments it,
        sets self.database_name, and saves the updated iteration to file.

        Ensures a unique name for each ChromaDB collection used.
        This is done so that the memory from the previous upload of documents
        don't interfere with the current iteration of the chatbot.
        """
        base = BASE_COLLECTION_DATABASE_NAME
        # with open(ITERATION_FILE_NAME, "r") as file:
        #     iteration = int(file.read())
        #
        # with open(ITERATION_FILE_NAME, "w") as file:
        #     file.write(str(iteration + 1))
        self.database_name = base + self.datetimeformatted

    # ✅ FIXED: Removed @st.cache_resource decorator and _self parameter
    def save_in_chromadb(self):
        """
        Saves all embedded chunks into ChromaDB in batches.
        ✅ FIXED: Now checks if embeddings exist and calls standalone function.
        """
        # ✅ FIXED: Ensure embeddings are created before saving
        if self.embeddings is None:
            self.create_embeddings()

        # ✅ FIXED: Use the standalone batched saving function
        save_to_chromadb_batched(
            self.texts,
            self.embeddings,
            self.chunks,
            self.collection,
            self.batch_size
        )
