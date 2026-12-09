import ollama
import numpy as np
import re

# 1. MODEL CONFIGURATION

language_model = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"

# 2. LOAD KNOWLEDGE BASE

def load_knowledge_base():

    with open("knowledge_base.txt", "r", encoding="utf-8") as file:
        text = file.read()

    if not text.strip():
        raise ValueError("knowledge_base.txt is empty.")

    print("Knowledge base loaded successfully!")

    return text

# 3. SPLIT TEXT INTO MEANINGFUL CHUNKS

def split_text(text, chunk_size=220, overlap=40):

    # Split the text using paragraph boundaries
    paragraphs = re.split(r"\n\s*\n", text.strip())

    chunks = []
    current_chunk = []
    current_word_count = 0

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        words = paragraph.split()

        # Handle paragraphs that are too large
        if len(words) > chunk_size:

            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_word_count = 0

            start = 0

            while start < len(words):

                end = start + chunk_size

                chunk = " ".join(words[start:end])
                chunks.append(chunk)

                if end >= len(words):
                    break

                start = end - overlap

            continue

        # Add paragraph if it fits
        if current_word_count + len(words) <= chunk_size:

            current_chunk.append(paragraph)
            current_word_count += len(words)

        else:

            # Save the previous chunk
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))

            # Start a new chunk with the current paragraph
            current_chunk = [paragraph]
            current_word_count = len(words)

    # Save the final chunk
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    print(f"Created {len(chunks)} meaningful chunks.")

    return chunks


# 4. GENERATE EMBEDDINGS

def get_embedding(text):

    response = ollama.embed(
        model=embedding_model,
        input=text
    )

    return response["embeddings"][0]


# 5. CREATE VECTOR DATABASE

def create_vector_database(chunks):

    vector_database = []

    print("\nGenerating embeddings...")

    for i, chunk in enumerate(chunks):

        embedding = get_embedding(chunk)

        vector_database.append({
            "text": chunk,
            "embedding": embedding
        })

        print(f"Embedded chunk {i + 1}/{len(chunks)}")

    print("\nVector database created successfully!")

    return vector_database


# 6. COSINE SIMILARITY

def cosine_similarity(vec1, vec2):

    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    dot_product = np.dot(vec1, vec2)

    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return float(dot_product / (norm1 * norm2))


# 7. RETRIEVE RELEVANT CHUNKS

def retrieve_relevant_chunks(question, vector_database, top_k=4):

    question_embedding = get_embedding(question)

    similarities = []

    for item in vector_database:

        score = cosine_similarity(
            question_embedding,
            item["embedding"]
        )

        similarities.append({
            "text": item["text"],
            "score": score
        })

    # Sort by similarity score
    similarities.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return similarities[:top_k]


# 8. GENERATE ANSWER USING LLAMA

def generate_answer(question, relevant_chunks):

    if not relevant_chunks:
        return "The knowledge base does not contain enough information."

    context = "\n\n".join(
        item["text"] for item in relevant_chunks
    )

    prompt = f"""
You are a Wildlife and Nature question-answering assistant.

Your task is to answer the user's question using the CONTEXT only.

STRICT RULES:

1. Use only facts explicitly available in the context.
2. Do not use outside knowledge or your own assumptions.
3. Do not invent facts, examples, definitions, or explanations.
4. Do not add information that is not supported by the context.
5. If the context contains the answer, explain it clearly and accurately.
6. If the context does not contain the answer, reply exactly:
   "The knowledge base does not contain enough information."
7. Do not contradict the context.
8. Keep the answer focused on the question.
9. Use simple English.
10. Do not mention the context, chunks, embeddings, or retrieval process.

CONTEXT:
{context}

QUESTION:
{question}

FINAL ANSWER:
"""

    response = ollama.chat(
        model=language_model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.0,
            "num_predict": 250
        }
    )

    return response["message"]["content"].strip()


# 9. INITIALIZE RAG SYSTEM

def initialize_rag():

    text = load_knowledge_base()

    chunks = split_text(text)

    vector_database = create_vector_database(chunks)

    print("\nRAG system initialized successfully!")

    return vector_database
