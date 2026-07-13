# Retrieval-Augmented Generation (RAG) System

This repository contains a Retrieval-Augmented Generation (RAG) application built using Python, LangChain, vector databases, and Large Language Models (LLMs).

The project enables users to upload documents, convert them into vector embeddings, store them in a vector database, and query the documents using natural language. Relevant information is retrieved from the document collection and provided to the language model to generate context-aware responses.

---

## Concepts Explored

* Retrieval-Augmented Generation (RAG)
* Large Language Models (LLMs)
* Document Loading and Processing
* Text Chunking
* Vector Embeddings
* Semantic Search
* Vector Databases
* Context-Aware Question Answering
* Prompt Engineering
* Document-Based AI Assistants

---

## Project Structure

```text
RAG/
│
├── document loaders/       # Document loading and preprocessing modules
├── vector store/           # Vector store related implementations
├── chroma-db/              # ChromaDB vector database storage
├── uploads/                # Uploaded source documents
│
├── app.py                  # Streamlit user interface
├── create_database.py      # Creates and stores vector embeddings
├── main.py                 # Basic RAG implementation
├── (pdf)main.py            # PDF-based RAG workflow
├── (DLpdf)main.py          # Enhanced document loading workflow
│
├── .env                    # Environment variables (ignored by Git)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Folder Description

### document loaders/

Contains document loading and preprocessing logic. These modules are responsible for reading source documents and preparing them for chunking and embedding generation.

### vector store/

Contains implementations related to storing and retrieving vector embeddings used during semantic search.

### chroma-db/

Stores the ChromaDB vector database generated from processed documents. This database enables efficient similarity search during retrieval.

### uploads/

Stores user-uploaded documents that are processed and indexed by the RAG pipeline.

---

## Key Files

### app.py

The Streamlit-based user interface that allows users to upload documents and interact with the RAG system through natural language queries.

### create_database.py

Processes documents, generates embeddings, and stores them in the vector database for retrieval.

### main.py

Core implementation of the Retrieval-Augmented Generation workflow.

### (pdf)main.py

Implementation focused on question answering over PDF documents.

### (DLpdf)main.py

Extended document-loading implementation with enhanced document processing capabilities.

---

## Technologies Used

* Python 3.x
* LangChain
* Streamlit
* ChromaDB
* Hugging Face Embeddings
* OpenAI / LLM APIs
* python-dotenv

---

## RAG Workflow

1. Upload a document.
2. Load and preprocess document content.
3. Split text into smaller chunks.
4. Generate vector embeddings.
5. Store embeddings in ChromaDB.
6. Convert user questions into embeddings.
7. Retrieve the most relevant document chunks.
8. Provide retrieved context to the LLM.
9. Generate accurate, context-aware responses.

---

## Purpose

This project serves as a practical implementation of Retrieval-Augmented Generation, demonstrating how external knowledge sources can be integrated with Large Language Models to improve response accuracy and reduce hallucinations. The repository explores the complete RAG pipeline, from document ingestion and vector storage to retrieval and answer generation.
