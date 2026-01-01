# AutoSAR RAG Assistant - 

## 🤖 What is this?

A Retrieval-Augmented Generation (RAG) system that processes AutoSAR standard documents to provide concise, accurate responses to AutoSAR-related queries. Responses are strictly bounded by the document content—unknown topics receive a clear "not aware" message.
**Think of it as:** ChatGPT that knows about standard AUTOSAR document and can answer questions about it.

---------------------------------------

## 🎯 Features

By completing this project, you'll have an AI assistant that can provide:

    - Document-Specific Answers: Leverages embedded AutoSAR standards for precise retrieval.

    - Scoped Responses: No hallucination; rejects out-of-scope queries.

    - Concise Output: Streamlined answers focused on query relevance.

    - Local/Cloud Deployable: Runs on standard Python environments.


---------------------------------------

## 📝 Implementation Steps

    The project requires implementing 7 main steps:

1. **Prepare Your Documents** - Add your own documents to the data directory
2. **Document Loading** - Load documents from files into the system
3. **Text Chunking** - Split documents into smaller, searchable chunks
4. **Document Ingestion** - Process and store documents in the vector database  
5. **Similarity Search** - Find relevant documents based on queries
6. **RAG Prompt Template** - Design effective prompts for the LLM
7. **RAG Query Pipeline** - Complete query-response pipeline using retrieved context

---------------------------------------

### Step 1: Prepare Your Documents


The `data/` directory contains Autosar Documents on various Autosar module. Replace these with documents relevant to your module (Ex: COM, DCM, SomeIp etc):

```
data/
├── AUTOSAR_your_topic_1.pdf
├── AUTOSAR_your_topic_2.pdf
└── AUTOSAR_your_topic_3.pdf
```

---------------------------------------

### Step 2: Implement Document Loading

**Location:** `src/app.py`


**Function load_documents()**
    
    The `load_documents()` function scans a specified directory for PDF files only, strictly enforcing AutoSAR document compliance by raising an error for any non-PDF format. For each valid PDF, it uses PyPDFLoader to extract text from all pages, concatenates them into a single continuous string separated by newlines, and collects these full-document texts into a list. This approach treats each PDF as one semantic unit for subsequent chunking and embedding in the RAG pipeline, ensuring clean loading of complete AutoSAR specifications while preventing memory issues from improper file types.

---------------------------------------

### Step 3: Implement Text Chunking

**Location:** `src/vectordb.py`
    
```python
def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:

```

    The chunk_text method splits long AutoSAR document text into smaller, overlapping chunks (default 500 characters) using RecursiveCharacterTextSplitter, which intelligently breaks at natural boundaries like paragraphs, sentences, periods, and spaces to preserve semantic meaning, with 100-character overlap to maintain context across chunks. The add_documents method then processes a list of full documents by chunking each non-empty one, generating unique metadata (document ID and chunk index) and IDs for traceability, encodes all chunks into embeddings using the sentence transformer model with a progress bar, and stores everything in the Chroma vector database via the collection's add method, enabling efficient semantic retrieval while tracking chunk origins back to specific AutoSAR documents for precise RAG responses.

---------------------------------------

### Step 4: Implement Document Ingestion

**Location:** `src/vectordb.py`

```python
def add_documents(self, documents: List[Dict[str, Any]]) -> None:
```

    The add_documents method processes a list of AutoSAR documents by iterating through each one, skipping any empty content, and chunking the valid text into smaller pieces using the internal chunk_text method, then creates structured metadata for every chunk (including document index and chunk position within it) along with unique IDs like "doc_0_chunk_5" for traceability. It batches all chunks together, generates dense vector embeddings using the sentence transformer model with a progress bar for monitoring, and finally stores everything persistently in the Chroma vector collection, enabling fast semantic similarity searches during query time while maintaining precise links back to the original document and chunk positions for accurate RAG retrieval.

---------------------------------------

### Step 5: Implement Similarity Search

**Location:** `src/vectordb.py`

```python
def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
```

    The search method performs semantic retrieval in the AutoSAR RAG system by converting the user's query into a vector embedding using the same sentence transformer model as the documents, then querying the Chroma vector database for the top N most similar chunks (default 5), returning a structured dictionary with the matching document texts, their metadata (doc_id/chunk_id), similarity distances, and IDs. It handles empty queries gracefully, ensures embedding compatibility by converting to list format if needed, and returns empty results with clear messaging when no relevant AutoSAR content matches, enabling the downstream LLM to determine if the query falls within the document scope before generating a response.

---------------------------------------

### Step 6: Implement RAG Prompt Template

**Location:** `src/app.py`

    The prompt template defines a strict retrieval-augmented generation chain for the AutoSAR RAG system, instructing the LLM to act solely as a document-bounded assistant that answers questions using only the provided context from retrieved chunks, with rigid rules prohibiting any external knowledge, explanations, or expansions beyond what's explicitly stated. It enforces concise responses by mandating exact short definitions when available, and requires the precise rejection phrase "The information is not available in the provided documents" for out-of-scope queries, then chains this template directly with the configured LLM and a string output parser to produce scoped, hallucination-free responses limited strictly to AutoSAR document content.

---------------------------------------

### Step 7: Implement RAG Query Pipeline

**Location:** `src/app.py`

```python
def query(self, question: str, n_results: int = 3) -> Dict[str, Any]:
```

    The search method performs semantic retrieval in the AutoSAR RAG system by converting the user's query into a vector embedding using the same sentence transformer model as the documents, then querying the Chroma vector database for the top N most similar chunks (default 5), returning a structured dictionary with the matching document texts, their metadata (doc_id/chunk_id), similarity distances, and IDs. It handles empty queries gracefully, ensures embedding compatibility by converting to list format if needed, and returns empty results with clear messaging when no relevant AutoSAR content matches, enabling the downstream LLM to determine if the query falls within the document scope before generating a response.

---------------------------------------

## 🧪 Testing Your Implementation

### Test Individual Components

1. **Test chunking:**

   ```python
   from src.vectordb import VectorDB
   vdb = VectorDB()
   chunks = vdb.chunk_text("Your test text here...")
   print(f"Created {len(chunks)} chunks")
   ```
2. **Test document loading:**

   ```python
   documents = [{"content": "Test document", "metadata": {"title": "Test"}}]
   vdb.add_documents(documents)
   ```
3. **Test search:**

   ```python
   results = vdb.search("your test query")
   print(f"Found {len(results['documents'])} results")
   ```

### Test Full System

Once implemented, run:

```bash
python src/app.py
```

Try these example questions:

- "What is XCP?"
- "How does XCP works over CAN?"
- "Does XCP supports LIN?"

---------------------------------------

## 🚀 Setup Instructions

### Prerequisites

Before starting, make sure you have:

- Python 3.8 or higher installed
- An API key from **one** of these providers:
  - [OpenAI](https://platform.openai.com/api-keys) (most popular)
  - [Groq](https://console.groq.com/keys) (free tier available)
  - [Google AI](https://aistudio.google.com/app/apikey) (competitive pricing)

### Quick Setup

1. **Clone and install dependencies:**

   ```bash
   git clone https://github.com/PrasadM033/AutoSAR-RAG-Assistant 
   cd rt-aaidc-project1-template
   pip install -r requirements.txt
   ```

2. **Configure your API key:**

   ```bash
   # Create environment file (choose the method that works on your system)
   cp .env.example .env    # Linux/Mac
   copy .env.example .env  # Windows
   ```

   Edit `.env` and add your API key:

   ```
   OPENAI_API_KEY=your_key_here
   # OR
   GROQ_API_KEY=your_key_here  
   # OR
   GOOGLE_API_KEY=your_key_here
   ```


---

## 📁 Project Structure

```
rt-aaidc-project1-template/
├── src/
│   ├── app.py           # Main RAG application (implement Steps 2, 6-7)
│   └── vectordb.py      # Vector database wrapper (implement Steps 3-5)
├── data/               # Replace with your documents (Step 1)
│   ├── *.txt          # Your text files here
├── requirements.txt    # All dependencies included
├── .env.example       # Environment template
└── README.md          # This guide
```

---


