
import ollama
import numpy as np

# -----------------------------------
# 1. MODEL CONFIGURATION
# -----------------------------------

language_model = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"


# -----------------------------------
# 2. LOAD KNOWLEDGE BASE
# -----------------------------------

def load_knowledge_base():

    with open("knowledge_base.txt", "r", encoding="utf-8") as file:
        text = file.read()

    print("Knowledge base loaded successfully!")

    return text


# -----------------------------------
# 3. SPLIT TEXT INTO CHUNKS
# -----------------------------------

def split_text(text, chunk_size=500):

    words = text.split()

    chunks = []

    for i in range(0, len(words), chunk_size):

        chunk = " ".join(words[i:i + chunk_size])

        chunks.append(chunk)

    print(f"Created {len(chunks)} text chunks.")

    return chunks


# -----------------------------------
# 4. GENERATE EMBEDDINGS
# -----------------------------------

def get_embedding(text):

    response = ollama.embed(
        model=embedding_model,
        input=text
    )

    return response["embeddings"][0]


# -----------------------------------
# 5. STORE CHUNKS AND EMBEDDINGS
# -----------------------------------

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


# -----------------------------------
# 6. COSINE SIMILARITY
# -----------------------------------

def cosine_similarity(vec1, vec2):

    vec1 = np.array(vec1)
    vec2 = np.array(vec2)

    dot_product = np.dot(vec1, vec2)

    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


# -----------------------------------
# 7. RETRIEVE RELEVANT CHUNKS
# -----------------------------------

def retrieve_relevant_chunks(question, vector_database, top_k=3):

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

    # Select top relevant chunks
    relevant_chunks = similarities[:top_k]

    return relevant_chunks


# -----------------------------------
# 8. GENERATE ANSWER USING LLAMA
# -----------------------------------

def generate_answer(question, relevant_chunks):

    context = "\n\n".join(
        [item["text"] for item in relevant_chunks]
    )

    prompt = f"""
You are a Wildlife and Nature question-answering assistant.

IMPORTANT RULES:

1. Answer the question using ONLY the provided context.
2. Do not use your own external knowledge.
3. Do not invent examples, definitions, or explanations.
4. Do not change the meaning of the context.
5. If the answer is available in the context,
   provide that answer directly.
6. If the answer is not available in the context,
   respond with:
   "The knowledge base does not contain enough information."
7. Never provide contradictory statements.

Write the answer in simple English.

Context:
{context}

Question:
{question}

Answer:
"""
    response = ollama.chat(
        model=language_model,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# -----------------------------------
# 9. MAIN PROGRAM
# -----------------------------------

def main():

    print("=" * 55)
    print("       WILDLIFE & NATURE RAG ASSISTANT")
    print("=" * 55)

    # Load knowledge base
    text = load_knowledge_base()

    # Split into chunks
    chunks = split_text(text)

    # Create vector database
    vector_database = create_vector_database(chunks)

    print("\nRAG Assistant is ready!")

    print("\nAsk questions about Wildlife and Nature.")
    print("Type 'exit' to stop the application.")

    # User interaction loop
    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("\nThank you for using Wildlife RAG Assistant!")
            break

        if not question:
            print("Please enter a question.")
            continue

        # Retrieve relevant chunks
        relevant_chunks = retrieve_relevant_chunks(
            question,
            vector_database
        )

        # Display retrieved information
        print("\n--- Retrieved Context ---")

        for i, item in enumerate(relevant_chunks):

            print(f"\nChunk {i + 1}")
            print(f"Similarity Score: {item['score']:.4f}")
            print(item["text"])

        # Generate final answer
        print("\n--- Generated Answer ---")

        answer = generate_answer(
            question,
            relevant_chunks
        )

        print("\nAssistant:", answer)


# -----------------------------------
# 10. EXECUTION
# -----------------------------------

if __name__ == "__main__":

    main()
