# Generative AI RAG Project

This is a simple Retrieval-Augmented Generation (RAG) system using LangChain, FAISS, and OpenAI.

## Features
- Splits text data into chunks
- Creates vector embeddings using OpenAI
- Stores embeddings in a FAISS vector database
- Retrieves relevant context for user queries
- Uses GPT model to generate accurate answers

## Requirements
Install dependencies:
```
pip install -r requirements.txt
```

## Run the project
1. Add your OpenAI API key in a `.env` file:
```
OPENAI_API_KEY=your_api_key_here
```
2. Run:
```
python main.py
```

## Example Usage
```
Ask a question (or type 'exit'): What does Kaleris provide?
Answer: Kaleris provides cloud-based supply chain execution and visibility technology solutions.
```
