
import streamlit as st

from main import (
    initialize_rag,
    retrieve_relevant_chunks,
    generate_answer
)


# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Wildlife RAG Assistant",
    page_icon="🌿",
    layout="centered"
)


# -----------------------------------
# 2. APPLICATION HEADER
# -----------------------------------

st.title("🌿 Wildlife & Nature Assistant")

st.write(
    "Ask questions about wildlife, biodiversity, "
    "ecosystems and conservation."
)


# -----------------------------------
# 3. LOAD RAG SYSTEM
# -----------------------------------

@st.cache_resource
def load_rag():

    return initialize_rag()


try:

    vector_database = load_rag()

except Exception as error:

    st.error("Unable to load the knowledge base.")

    st.error(str(error))

    st.stop()


# -----------------------------------
# 4. INITIALIZE CHAT HISTORY
# -----------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# -----------------------------------
# 5. DISPLAY CHAT HISTORY
# -----------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# -----------------------------------
# 6. USER QUESTION
# -----------------------------------

question = st.chat_input(
    "Ask something about wildlife..."
)


if question:

    # Display user question
    with st.chat_message("user"):

        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Generate final answer
    with st.chat_message("assistant"):

        try:

            with st.spinner("Finding your answer..."):

                relevant_chunks = retrieve_relevant_chunks(
                    question,
                    vector_database,
                    top_k=4
                )

                answer = generate_answer(
                    question,
                    relevant_chunks
                )

            st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as error:

            st.error("Unable to generate an answer.")

            st.error(str(error))


# -----------------------------------
# 7. CLEAR CHAT
# -----------------------------------

st.divider()

if st.button("Clear Chat", use_container_width=True):

    st.session_state.messages = []

    st.rerun()


# -----------------------------------
# 8. FOOTER
# -----------------------------------

st.caption(
    "Wildlife & Nature RAG Assistant | "
    "Powered by Ollama, BGE Embeddings and Llama"
)
