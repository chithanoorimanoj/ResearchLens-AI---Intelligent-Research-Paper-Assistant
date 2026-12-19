# AI Research Paper Assistant Using RAG

## Project Overview

The AI Research Paper Assistant is an end-to-end Generative AI application built using Retrieval-Augmented Generation (RAG). It helps users retrieve relevant information, understand complex research papers, and generate context-aware answers from PDF documents.

The application uses a collection of 30 research papers as its knowledge base and provides an interactive question-answering interface through Streamlit.

## Key Features

- Research paper PDF processing
- Text extraction and chunking
- Semantic search using vector embeddings
- Context-aware question answering
- FAISS vector database integration
- Interactive Streamlit interface
- Reduced LLM hallucinations through document retrieval

## Technologies Used

- Python
- LangChain
- Large Language Models (LLMs)
- Hugging Face Embeddings
- FAISS Vector Database
- Groq API
- PyPDF
- Streamlit

## Project Architecture

Research Papers → Document Loading → Text Splitting → Embeddings → FAISS Vector Database → Relevant Context Retrieval → LLM → Generated Response

## Installation and Execution

Install the required dependencies:

`pip install -r requirements.txt`

Configure your API key securely and run the Streamlit application:

`streamlit run app.py`

## Real-World Applications

- Academic research assistance
- Research paper analysis
- Literature reviews
- Intelligent document search
- Knowledge discovery

## Conclusion

This project demonstrates the practical implementation of Retrieval-Augmented Generation, semantic search, vector databases, LLM integration, and end-to-end AI application deployment.

## Author

**Ch Manoj**

Data Science | Machine Learning | Deep Learning | Generative AI | Agentic AI
