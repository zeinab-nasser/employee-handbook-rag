import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from groq import Groq
import streamlit as st
import os


# =========================================================
# 1. Streamlit Page Configuration
# =========================================================

st.set_page_config(
    page_title="Employee Handbook Q&A",
    page_icon="📘",
    layout="centered"
)


# =========================================================
# 2. Custom Styling
# =========================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 2rem;
    }

    .title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        color: #666666;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .answer-box {
        background-color: #f7f9fc;
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        margin-top: 15px;
        margin-bottom: 25px;
    }

    .source-box {
        background-color: #f8fafc;
        padding: 12px 16px;
        border-radius: 8px;
        border: 1px solid #e5e7eb;
        margin-bottom: 8px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 3. Header
# =========================================================

st.markdown(
    '<div class="title">📘 Employee Handbook Q&A</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions and get answers based only on the employee handbook.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 4. Load PDF + Create Embeddings + FAISS
# =========================================================

@st.cache_resource
def load_rag_system():

    # -------------------------
    # Load PDF
    # -------------------------

    pdf_path = "data/employee_handbook.pdf"

    doc = pymupdf.open(pdf_path)

    documents = []

    for page_number, page in enumerate(doc):

        text = page.get_text()

        documents.append({
            "text": text,
            "metadata": {
                "source": "employee_handbook.pdf",
                "page": page_number + 1
            }
        })


    # -------------------------
    # Text Chunking
    # -------------------------

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = text_splitter.create_documents(
        [document["text"] for document in documents],
        metadatas=[
            document["metadata"]
            for document in documents
        ]
    )


    # -------------------------
    # Embeddings
    # -------------------------

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    chunk_texts = [
        chunk.page_content
        for chunk in chunks
    ]

    chunk_embeddings = embedding_model.encode(
        chunk_texts
    )


    # -------------------------
    # FAISS Index
    # -------------------------

    dimension = chunk_embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(chunk_embeddings)


    return (
        chunks,
        embedding_model,
        index
    )


# Load RAG system

with st.spinner("Loading employee handbook..."):

    chunks, embedding_model, index = load_rag_system()


# =========================================================
# 5. Prompt Template
# =========================================================

prompt_template = """
You are a helpful assistant answering questions about the provided document.

Answer the question using ONLY the information provided in the context.

Important instructions:
- If the context contains information that directly or partially answers the question,
  use that information to answer the question.
- Do not say that you don't have enough information if the context contains relevant information.
- Do not use any information that is not provided in the context.
- If the context does not contain enough relevant information to answer the question,
  say exactly:

"I don't have enough information to answer this question."

Context:
{context}

Question:
{question}

Answer:
"""


# =========================================================
# 6. Load Groq API
# =========================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = Groq(
    api_key=api_key
)


# =========================================================
# 7. Generate Answer
# =========================================================

def generate_answer(context, question):

    prompt = prompt_template.format(
        context=context,
        question=question
    )

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# =========================================================
# 8. Question Input
# =========================================================

question = st.text_area(
    "💬 Ask a question about the employee handbook:",
    placeholder="Example: What is the dress code policy?",
    height=100
)


# =========================================================
# 9. Ask Button
# =========================================================

ask_button = st.button(
    "🔍 Ask Question",
    use_container_width=True
)


# =========================================================
# 10. Retrieve & Answer
# =========================================================

if ask_button:

    if not question.strip():

        st.warning(
            "Please enter a question first."
        )

    else:

        with st.spinner("Searching the handbook..."):

            # -------------------------
            # Create Query Embedding
            # -------------------------

            query_embedding = embedding_model.encode(
                [question]
            )


            # -------------------------
            # Search FAISS
            # -------------------------

            distances, indices = index.search(
                query_embedding,
                k=3
            )


            # -------------------------
            # Retrieve Chunks
            # -------------------------

            retrieved_chunks = []

            for rank, idx in enumerate(
                indices[0],
                start=1
            ):

                retrieved_chunks.append({

                    "rank": rank,

                    "chunk_index": int(idx),

                    "distance": float(
                        distances[0][rank - 1]
                    ),

                    "content": chunks[idx].page_content,

                    "metadata": chunks[idx].metadata
                })


            # -------------------------
            # Build Context
            # -------------------------

            context = "\n\n".join(
                result["content"]
                for result in retrieved_chunks
            )


            # -------------------------
            # Generate Answer
            # -------------------------

            answer = generate_answer(
                context,
                question
            )


        # =================================================
        # 11. Display Answer
        # =================================================

        st.subheader("💡 Answer")

        st.markdown(
            f"""
            <div class="answer-box">
            {answer}
            </div>
            """,
            unsafe_allow_html=True
        )


        # =================================================
        # 12. Display Sources
        # =================================================

        if "I don't have enough information to answer this question." not in answer:

            st.subheader("📚 Sources")

            displayed_sources = set()

            for result in retrieved_chunks:

                source = result["metadata"]["source"]
                page = result["metadata"]["page"]

                source_key = (source, page)

                # Avoid duplicate sources

                if source_key not in displayed_sources:

                    displayed_sources.add(
                        source_key
                    )

                    st.markdown(
                        f"""
                        <div class="source-box">
                        📄 <strong>{source}</strong>
                        — Page {page}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )