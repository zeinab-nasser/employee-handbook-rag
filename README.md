# 📘 Employee Handbook Q&A — RAG Application

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about an employee handbook and receive answers grounded only in the information retrieved from the document.

The application combines PDF text extraction, semantic search, vector retrieval, and an LLM to provide document-based question answering with source page attribution.

---

## 🎯 Project Overview

This project demonstrates a complete **RAG (Retrieval-Augmented Generation)** pipeline for document question answering.

The system:

1. Loads an employee handbook PDF.
2. Extracts text from each page using PyMuPDF.
3. Splits the extracted text into overlapping chunks.
4. Converts document chunks into vector embeddings.
5. Stores the embeddings in a FAISS vector index.
6. Converts the user's question into an embedding.
7. Retrieves the most relevant document chunks using semantic similarity.
8. Builds a context from the retrieved chunks.
9. Sends the context and question to an LLM.
10. Generates a grounded answer using only the retrieved information.
11. Displays the answer and the relevant source pages through a Streamlit interface.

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

* **Python** — core programming language
* **PyMuPDF** — PDF text extraction
* **LangChain Text Splitters** — document chunking
* **Sentence Transformers** — text embeddings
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
├── test_rag.py
├── requirements.txt
├── README.md
└── .gitignore
```

> The `.env` file is used locally to store the Groq API key and is excluded from Git using `.gitignore`.

---

## ⚙️ How It Works

### 1. PDF Loading

The application uses **PyMuPDF** to extract text from every page of the employee handbook.

Each page is stored together with metadata containing the source filename and page number.

```python
doc = pymupdf.open(pdf_path)
```

Example metadata:

```text
source: employee_handbook.pdf
page: 13
```

Keeping the page number allows the application to display the source pages associated with retrieved information.

---

### 2. Text Chunking

The extracted text is divided into smaller overlapping chunks using:

```python
RecursiveCharacterTextSplitter
```

Configuration:

```text
Chunk size: 800
Chunk overlap: 100
```

The overlap helps preserve contextual information between neighboring chunks.

---

### 3. Embeddings

Each document chunk is converted into a numerical vector using:

```text
all-MiniLM-L6-v2
```

These embeddings represent the semantic meaning of the document chunks and allow the system to compare the meaning of a user's question with the content of the handbook.

---

### 4. FAISS Vector Search

The generated embeddings are stored in a FAISS index using:

```python
faiss.IndexFlatL2
```

When a user asks a question:

1. The question is converted into an embedding.
2. FAISS compares the query embedding with the document embeddings.
3. The top 3 most relevant chunks are retrieved.
4. The retrieved chunks are combined into the context used by the LLM.

---

### 5. LLM Answer Generation

The retrieved context is passed to the LLM together with the user's question.

The prompt instructs the model to:

* Use only information provided in the retrieved context.
* Avoid using external or general knowledge.
* Answer when the retrieved context contains relevant information.
* Avoid hallucinating unsupported information.
* Clearly indicate when sufficient information is not available.

When the retrieved context does not contain enough relevant information, the system returns:

> "I don't have enough information to answer this question."

---

## 🖥️ Streamlit Interface

The application provides a simple web interface where users can:

* Enter a question about the employee handbook.
* Retrieve an AI-generated answer.
* View the source pages used for the answer.
* Ask questions that are outside the document and receive a controlled response when sufficient information is unavailable.

Example:

```text
💬 Ask a question about the employee handbook:

What is the dress code policy?

🔍 Ask Question
```

Example result:

```text
💡 Answer

The Employer and its employees agree that there is either
no dress code required or a dress code may be required...
```

The relevant source pages are displayed below the answer.

---

## 🔎 Example Questions

The system can answer questions such as:

```text
What is the dress code policy?

What are the requirements for immigration law compliance?

What are the rules regarding workplace safety?

What is the company's policy on vacation days?
```

For questions that are not supported by the employee handbook, the system is designed to avoid generating unsupported information and instead respond:

```text
I don't have enough information to answer this question.
```

---

## 📊 Project Results

The employee handbook contains:

* **17 pages**
* **72 text chunks**
* **384-dimensional embeddings**
* **72 vectors stored in the FAISS index**

The system successfully retrieves relevant sections for questions covering topics such as:

* Immigration law compliance
* Dress code
* Vacation days
* Workplace safety
* Employee policies

---

## 🔐 Environment Variables

The Groq API key is stored locally in a `.env` file.

Create a `.env` file in the project root:

```text
GROQ_API_KEY=your_api_key_here
```

The `.env` file should **never be uploaded to GitHub**.

The project uses `.gitignore` to exclude sensitive and temporary files:

```text
.env
.venv/
__pycache__/
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/employee-handbook-rag.git
cd employee-handbook-rag
```

Create a virtual environment:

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

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🧪 Testing

The project also includes `test_rag.py` for testing the RAG pipeline from the command line.

Run:

```bash
python test_rag.py
```

The test script can be used to inspect:

* Number of PDF pages
* Number and size of chunks
* Chunk overlap
* Embedding dimensions
* FAISS index size
* Retrieved chunks
* Similarity distances
* Generated answers
* Source pages

---

## 💡 Key RAG Concepts Demonstrated

This project demonstrates practical understanding of:

* Document ingestion
* PDF text extraction
* Text chunking
* Chunk overlap
* Metadata preservation
* Text embeddings
* Semantic similarity search
* Vector indexing
* FAISS
* Retrieval-Augmented Generation
* Prompt engineering
* Context grounding
* Hallucination control
* Source attribution
* LLM-based question answering
* Streamlit application development

---

## 🎓 Project Goal

The goal of this project is to demonstrate how Large Language Models can be combined with document retrieval to build a practical and grounded question-answering application.

Instead of relying on the LLM's general knowledge, the system first retrieves relevant information from the employee handbook and then generates an answer based on that retrieved context.

This approach helps make the generated answers more relevant to the source document and reduces unsupported responses.
