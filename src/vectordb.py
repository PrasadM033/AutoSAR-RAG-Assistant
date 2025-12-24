import os
import chromadb
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


class VectorDB:
    """
    A simple vector database wrapper using ChromaDB with HuggingFace embeddings.
    """

    def __init__(self, collection_name: str = None, embedding_model: str = None):

        
        """
        Initialize the vector database.

        Args:
            collection_name: Name of the ChromaDB collection
            embedding_model: HuggingFace model name for embeddings
        """
        self.collection_name = collection_name or os.getenv(
            "CHROMA_COLLECTION_NAME", "rag_documents"
        )
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db")

        # Load embedding model
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "RAG document collection"},
        )


        print(f"Vector database initialized with collection: {self.collection_name}")

    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        Simple text chunking by splitting on spaces and grouping into chunks.

        Args:
            text: Input text to chunk
            chunk_size: Approximate number of characters per chunk

        Returns:
            List of text chunks
        """

        chunks = []

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap = 100, separators=["\n\n", "\n", ".", " ", ""])

        chunks =  text_splitter.split_text(text)  

        return chunks

    def add_documents(self, documents: List) -> None:
        """
        Add documents to the vector database.

        Args:
            documents: List of documents
        """
        all_chunks = []
        all_metadata = []
        all_ids = []


        for doc_idx, doc in enumerate(documents):
            content = doc
            
            if not content:
                print(f"Skipping the empty document at index {doc_idx}")
                continue
            
            chunks = self.chunk_text(content)

            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)

                chunk_metadata = {  
                "doc_id": doc_idx,
                "chunk_id": chunk_idx,
                }
                all_metadata.append(chunk_metadata)
                # unique ID per chunk
                all_ids.append(f"doc_{doc_idx}_chunk_{chunk_idx}")
               
        if not all_chunks:
            print("No chunks added to DB")
            return
        print("**********Generating embeddings...**********")
        embeddings = self.embedding_model.encode(
        all_chunks,
        show_progress_bar=True)
            

        print(f"**********Processing {len(documents)} documents...**********")
        
        self.collection.add(documents = all_chunks,
                metadatas  = all_metadata,
                embeddings = embeddings,
                ids = all_ids)
        print("Documents added to vector database")

    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Search for similar documents in the vector database.

        Args:
            query: Search query
            n_results: Number of results to return

        Returns:
            Dictionary containing search results with keys: 'documents', 'metadatas', 'distances', 'ids'
        """
        if not query:
            print("**********empty query provided**********")
        
        

        print(f"**********searching for: '{query}**********'")
        query_embedding = self.embedding_model.encode([query])
        
        if hasattr(query_embedding, "tolist"):
            query_embedding = query_embedding.tolist()
            #print("If statement in search executed")
            
        results = self.collection.query(
            query_embeddings = query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        if not results or not results.get("documents"):
            print("************No results found.**************")
            return {
                "documents": [],
                "metadatas": [],
                "distances": [],
                "ids": [],
            }              
        return {  
        "documents": results.get("documents", [])[0],
        "metadatas": results.get("metadatas", [])[0],
        "distances": results.get("distances", [])[0],
        "ids": results.get("ids", [])[0],
            }



