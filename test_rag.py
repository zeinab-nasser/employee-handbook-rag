import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from groq import Groq
import os


# =========================
# 1. Load PDF
# =========================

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

print("Number of pages:", len(doc))
print("Number of documents:", len(documents))


# =========================
# 2. Text Chunking
# =========================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = text_splitter.create_documents(
    [document["text"] for document in documents],
    metadatas=[document["metadata"] for document in documents]
)

chunk_lengths = [len(chunk.page_content) for chunk in chunks]

print("\nMinimum chunk length:", min(chunk_lengths))
print("Maximum chunk length:", max(chunk_lengths))
print("Average chunk length:", sum(chunk_lengths) / len(chunk_lengths))


# =========================
# 3. Test Chunk Overlap
# =========================

print("\n--- Overlap Test ---")

chunk_1 = chunks[34].page_content
chunk_2 = chunks[35].page_content

print("\nLast 150 characters of Chunk 35:")
print(chunk_1[-150:])

print("\nFirst 150 characters of Chunk 36:")
print(chunk_2[:150])


# =========================
# 4. Create Embeddings
# =========================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_texts = [chunk.page_content for chunk in chunks]

chunk_embeddings = embedding_model.encode(chunk_texts)

print("\nNumber of embeddings:", len(chunk_embeddings))
print("Embedding dimensions:", chunk_embeddings.shape)


# =========================
# 5. Create FAISS Index
# =========================

dimension = chunk_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(chunk_embeddings)

print("\nNumber of vectors in FAISS index:")
print(index.ntotal)


# =========================
# 6. User Query
# =========================

query = input("\nEnter your question: ")

query_embedding = embedding_model.encode([query])


# =========================
# 7. Retrieve Relevant Chunks
# =========================

distances, indices = index.search(query_embedding, k=3)

retrieved_chunks = []

for rank, idx in enumerate(indices[0], start=1):
    retrieved_chunks.append({
        "rank": rank,
        "chunk_index": int(idx),
        "distance": float(distances[0][rank - 1]),
        "content": chunks[idx].page_content,
        "metadata": chunks[idx].metadata
    })


print("\nRetrieved chunks:")

for result in retrieved_chunks:
    print(f"\n--- Result {result['rank']} ---")
    print(f"Chunk index: {result['chunk_index']}")
    print(f"Distance: {result['distance']}")
    print(f"Metadata: {result['metadata']}")
    print(f"Content:\n{result['content']}")


# =========================
# 8. Build Context
# =========================

context = "\n\n".join(
    result["content"] for result in retrieved_chunks
)

print("\n--- Retrieved Context ---")
print(context)


# =========================
# 9. Prompt Template
# =========================

prompt_template = """
You are a helpful assistant answering questions about the provided document.

Answer the question using ONLY the information provided in the context.

Important instructions:
- If the context contains information that directly or partially answers the question, use that information to answer the question.
- Do not say that you don't have enough information if the context contains relevant information.
- Do not use any information that is not provided in the context.
- If the context does not contain enough relevant information to answer the question, say exactly:
"I don't have enough information to answer this question."

Context:
{context}

Question:
{question}

Answer:
"""


# =========================
# 10. Load Groq API
# =========================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)


# =========================
# 11. Generate Answer
# =========================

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


# =========================
# 12. Final Answer
# =========================

answer = generate_answer(context, query)

print("\n--- Final Answer ---")
print(answer)


print("\n--- Sources ---")

for result in retrieved_chunks:
    print(
        f"- {result['metadata']['source']}, "
        f"Page {result['metadata']['page']}"
    )
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from groq import Groq
import os


# =========================
# 1. Load PDF
# =========================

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

print("Number of pages:", len(doc))
print("Number of documents:", len(documents))


# =========================
# 2. Text Chunking
# =========================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = text_splitter.create_documents(
    [document["text"] for document in documents],
    metadatas=[document["metadata"] for document in documents]
)

chunk_lengths = [len(chunk.page_content) for chunk in chunks]

print("\nMinimum chunk length:", min(chunk_lengths))
print("Maximum chunk length:", max(chunk_lengths))
print("Average chunk length:", sum(chunk_lengths) / len(chunk_lengths))


# =========================
# 3. Test Chunk Overlap
# =========================

print("\n--- Overlap Test ---")

chunk_1 = chunks[34].page_content
chunk_2 = chunks[35].page_content

print("\nLast 150 characters of Chunk 35:")
print(chunk_1[-150:])

print("\nFirst 150 characters of Chunk 36:")
print(chunk_2[:150])


# =========================
# 4. Create Embeddings
# =========================

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_texts = [chunk.page_content for chunk in chunks]

chunk_embeddings = embedding_model.encode(chunk_texts)

print("\nNumber of embeddings:", len(chunk_embeddings))
print("Embedding dimensions:", chunk_embeddings.shape)


# =========================
# 5. Create FAISS Index
# =========================

dimension = chunk_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(chunk_embeddings)

print("\nNumber of vectors in FAISS index:")
print(index.ntotal)


# =========================
# 6. User Query
# =========================

query = input("\nEnter your question: ")

query_embedding = embedding_model.encode([query])


# =========================
# 7. Retrieve Relevant Chunks
# =========================

distances, indices = index.search(query_embedding, k=3)

retrieved_chunks = []

for rank, idx in enumerate(indices[0], start=1):
    retrieved_chunks.append({
        "rank": rank,
        "chunk_index": int(idx),
        "distance": float(distances[0][rank - 1]),
        "content": chunks[idx].page_content,
        "metadata": chunks[idx].metadata
    })


print("\nRetrieved chunks:")

for result in retrieved_chunks:
    print(f"\n--- Result {result['rank']} ---")
    print(f"Chunk index: {result['chunk_index']}")
    print(f"Distance: {result['distance']}")
    print(f"Metadata: {result['metadata']}")
    print(f"Content:\n{result['content']}")


# =========================
# 8. Build Context
# =========================

context = "\n\n".join(
    result["content"] for result in retrieved_chunks
)

print("\n--- Retrieved Context ---")
print(context)


# =========================
# 9. Prompt Template
# =========================

prompt_template = """
You are a helpful assistant answering questions about the provided document.

Answer the question using ONLY the information provided in the context.

Important instructions:
- If the context contains information that directly or partially answers the question, use that information to answer the question.
- Do not say that you don't have enough information if the context contains relevant information.
- Do not use any information that is not provided in the context.
- If the context does not contain enough relevant information to answer the question, say exactly:
"I don't have enough information to answer this question."

Context:
{context}

Question:
{question}

Answer:
"""


# =========================
# 10. Load Groq API
# =========================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key)


# =========================
# 11. Generate Answer
# =========================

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


# =========================
# 12. Final Answer
# =========================

answer = generate_answer(context, query)

print("\n--- Final Answer ---")
print(answer)


print("\n--- Sources ---")

for result in retrieved_chunks:
    print(
        f"- {result['metadata']['source']}, "
        f"Page {result['metadata']['page']}"
    )
