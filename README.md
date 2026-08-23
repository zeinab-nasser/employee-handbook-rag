# 📘 Employee Handbook Q&A — RAG Application

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about an employee handbook and receive answers based only on the information available in the document.

The application uses semantic search to retrieve relevant sections from the PDF and an LLM to generate a grounded answer based on the retrieved context.

---

## 🎯 Project Overview

This project demonstrates how to build a complete **RAG (Retrieval-Augmented Generation)** pipeline for document question answering.

The system:

1. Loads an employee handbook PDF.
2. Extracts text from the document.
3. Splits the text into smaller chunks.
4. Converts the chunks into vector embeddings.
5. Stores the embeddings in a FAISS vector index.
6. Converts the user's question into an embedding.
7. Retrieves the most relevant document chunks.
8. Sends the retrieved context to an LLM.
9. Generates an answer using only the retrieved information.
10. Displays the answer and the source pages in a Streamlit interface.

---

## 🧠 RAG Pipeline

```text
Employee Handbook PDF
        ↓
   Text Extraction
        ↓
     Chunking
        ↓
   Text Embeddings
        ↓
    FAISS Index
        ↓
   User Question
        ↓
 Query Embedding
        ↓
 Semantic Search
        ↓
 Relevant Chunks
        ↓
     Context
        ↓
       LLM
        ↓
     Answer
        ↓
 Answer + Sources
```

---

## 🛠️ Technologies Used

* **Python**
* **PyMuPDF** — PDF text extraction
* **LangChain Text Splitters** — text chunking
* **Sentence Transformers** — generating text embeddings
* **FAISS** — vector similarity search
* **Groq API** — LLM inference
* **Streamlit** — web interface
* **python-dotenv** — environment variable management

### Embedding Model

`all-MiniLM-L6-v2`

### LLM

`openai/gpt-oss-20b`

---

## 📂 Project Structure

```text
rag-document-qa/
│
├── data/
│   └── employee_handbook.pdf
│
├── app.py
├── test_pdf.py
├── requirements.txt
├── README.md
├── .gitignore
└── .env
```

> `.env`, `.venv/`, and other sensitive or temporary files are excluded from Git using `.gitignore`.

---

## ⚙️ How It Works

### 1. PDF Loading

The application uses PyMuPDF to extract text from each page of the employee handbook while preserving the page number as metadata.

```python
doc = pymupdf.open(pdf_path)
```

Each document chunk keeps metadata such as:

```text
source: employee_handbook.pdf
page: page number
```

This allows the application to display the source page used for an answer.

---

### 2. Text Chunking

The extracted text is divided into smaller chunks using:

```python
RecursiveCharacterTextSplitter
```

The project uses:

```text
Chunk size: 800
Chunk overlap: 100
```

The overlap helps preserve context between neighboring chunks.

---

### 3. Embeddings

Each text chunk is converted into a numerical vector using:

```text
all-MiniLM-L6-v2
```

The resulting vectors represent the semantic meaning of the document chunks.

---

### 4. FAISS Vector Search

The embeddings are stored in a FAISS index:

```python
faiss.IndexFlatL2
```

When a user asks a question, the question is also converted into an embedding.

FAISS then retrieves the most semantically relevant chunks from the document.

---

### 5. LLM Answer Generation

The retrieved chunks are combined into a context and sent to the LLM.

The prompt instructs the model to:

* Use only the retrieved context.
* Avoid using outside information.
* Answer when the context contains relevant information.
* Clearly state when the information is not available.

If the document does not contain enough information, the application returns:

> "I don't have enough information to answer this question."

---

## 🖥️ Streamlit Interface

The application provides a simple user interface where users can:

* Enter a question.
* Retrieve an answer from the employee handbook.
* View the source pages used to generate the answer.

Example:

```text
💬 Ask a question about the employee handbook:

What is the dress code policy?

🔍 Ask Question
```

The result displays:

```text
💡 Answer

The Employer and its employees agree that there is either
no dress code required or a dress code may be required...
```

And the relevant source pages are displayed below the answer.

---

## 🔎 Example Questions

Questions that can be answered from the document include:

```text
What is the dress code policy?

What are the requirements for immigration law compliance?

What are the rules regarding workplace safety?

What is the company's policy on vacation days?
```

For questions outside the document, the system is designed to avoid hallucinating information and instead respond that sufficient information is not available.

---

## 🔐 Environment Variables

The Groq API key is stored in a `.env` file.

Example:

```text
GROQ_API_KEY=your_api_key_here
```

The `.env` file should **never be uploaded to GitHub**.

The project includes it in `.gitignore`:

```text
.env
.venv/
__pycache__/
```

---

## 🚀 Installation

Clone the repository and create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your Groq API key:

```text
GROQ_API_KEY=your_api_key_here
```

---

## ▶️ Run the Application

Start the Streamlit application with:

```bash
streamlit run app.py
```

The application will open in the browser.

---

## 📊 Project Results

The employee handbook contains:

* **17 pages**
* **72 text chunks**
* **384-dimensional embeddings**
* **72 vectors stored in the FAISS index**

The system successfully retrieves relevant sections for questions about topics such as:

* Immigration law compliance
* Dress code
* Vacation days
* Workplace safety
* Other employee handbook policies

---

## 💡 Key RAG Concepts Demonstrated

This project demonstrates practical understanding of:

* Document ingestion
* PDF text extraction
* Text chunking
* Chunk overlap
* Embeddings
* Semantic similarity search
* Vector databases
* FAISS
* Retrieval-Augmented Generation
* Prompt engineering
* Context grounding
* Source attribution
* LLM-based question answering
* Streamlit deployment/interface

---

## 🎓 Project Goal

The goal of this project is to demonstrate how Large Language Models can be combined with document retrieval to create a reliable question-answering system that is grounded in a specific knowledge source.

Instead of asking the LLM to answer from its general knowledge, the system first retrieves relevant information from the employee handbook and then generates an answer based on that retrieved context.
