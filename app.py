import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------
# Environment
# ---------------------------------------------------------

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Conversational PDF Chatbot",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Conversational RAG With PDF Chat")
st.write(
    "Upload a PDF and ask questions about its content. "
    "The chatbot uses RAG with chat history."
)


# ---------------------------------------------------------
# Embeddings
# ---------------------------------------------------------

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


embeddings = get_embeddings()


# ---------------------------------------------------------
# Session state for chat histories
# ---------------------------------------------------------

if "store" not in st.session_state:
    st.session_state.store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """
    Return the chat history for a given session ID.
    """

    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()

    return st.session_state.store[session_id]


# ---------------------------------------------------------
# Groq API Key
# ---------------------------------------------------------

api_key = st.text_input(
    "Enter your Groq API Key",
    type="password",
)


if api_key:

    # -----------------------------------------------------
    # LLM
    # -----------------------------------------------------

    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=api_key,
        temperature=0,
    )

    # -----------------------------------------------------
    # Session ID
    # -----------------------------------------------------

    session_id = st.text_input(
        "Enter a session ID for chat history:",
        value="default_session",
    )

    # -----------------------------------------------------
    # PDF Upload
    # -----------------------------------------------------

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"],
    )

    if uploaded_file is not None:

        # -------------------------------------------------
        # Save uploaded PDF temporarily
        # -------------------------------------------------

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf",
        ) as tmp_file:

            tmp_file.write(uploaded_file.getbuffer())
            pdf_path = tmp_file.name

        try:

            # -------------------------------------------------
            # Load PDF
            # -------------------------------------------------

            loader = PyPDFLoader(pdf_path)

            documents = loader.load()

            st.success(
                f"PDF loaded successfully! "
                f"{len(documents)} pages found."
            )

            # -------------------------------------------------
            # Split documents
            # -------------------------------------------------

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
            )

            split_docs = text_splitter.split_documents(documents)

            st.write(
                f"Created {len(split_docs)} document chunks."
            )

            # -------------------------------------------------
            # Create vector store
            # -------------------------------------------------

            vectorstore = Chroma.from_documents(
                documents=split_docs,
                embedding=embeddings,
            )

            # -------------------------------------------------
            # Retriever
            # -------------------------------------------------

            retriever = vectorstore.as_retriever(
                search_kwargs={"k": 4}
            )

            # -------------------------------------------------
            # Contextualize question
            # -------------------------------------------------

            contextualize_q_system_prompt = (
                "Given a chat history and the latest user question "
                "which might reference context in the chat history, "
                "formulate a standalone question which can be "
                "understood without the chat history. "
                "Do NOT answer the question. "
                "Just reformulate it if necessary."
            )

            contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        contextualize_q_system_prompt,
                    ),
                    MessagesPlaceholder(
                        variable_name="chat_history"
                    ),
                    (
                        "human",
                        "{input}",
                    ),
                ]
            )

            # -------------------------------------------------
            # History-aware retriever
            # -------------------------------------------------

            history_aware_retriever = (
                create_history_aware_retriever(
                    llm,
                    retriever,
                    contextualize_q_prompt,
                )
            )

            # -------------------------------------------------
            # Question answering prompt
            # -------------------------------------------------

            system_prompt = (
                "You are a helpful assistant for answering "
                "questions about a PDF document.\n\n"

                "Use the following retrieved context to answer "
                "the user's question.\n\n"

                "If the answer cannot be found in the provided "
                "context, say exactly: "
                "'I don't know based on the provided document.'\n\n"

                "Do not make up information.\n\n"

                "Context:\n"
                "{context}"
            )

            qa_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        system_prompt,
                    ),
                    MessagesPlaceholder(
                        variable_name="chat_history"
                    ),
                    (
                        "human",
                        "{input}",
                    ),
                ]
            )

            # -------------------------------------------------
            # Document QA chain
            # -------------------------------------------------

            question_answer_chain = (
                create_stuff_documents_chain(
                    llm,
                    qa_prompt,
                )
            )

            # -------------------------------------------------
            # Complete RAG chain
            # -------------------------------------------------

            rag_chain = create_retrieval_chain(
                history_aware_retriever,
                question_answer_chain,
            )

            # -------------------------------------------------
            # Add message history
            # -------------------------------------------------

            conversational_rag_chain = (
                RunnableWithMessageHistory(
                    rag_chain,
                    get_session_history,
                    input_messages_key="input",
                    history_messages_key="chat_history",
                    output_messages_key="answer",
                )
            )

            # -------------------------------------------------
            # Chat interface
            # -------------------------------------------------

            user_input = st.text_input(
                "Ask a question about the uploaded PDF:"
            )

            if user_input:

                response = conversational_rag_chain.invoke(
                    {
                        "input": user_input
                    },
                    config={
                        "configurable": {
                            "session_id": session_id
                        }
                    },
                )

                # ---------------------------------------------
                # Display answer
                # ---------------------------------------------

                st.subheader("Answer")

                st.write(
                    response["answer"]
                )

                # ---------------------------------------------
                # Show chat history
                # ---------------------------------------------

                with st.expander("View Chat History"):

                    history = get_session_history(
                        session_id
                    )

                    for message in history.messages:

                        if message.type == "human":
                            st.markdown(
                                f"**You:** {message.content}"
                            )

                        elif message.type == "ai":
                            st.markdown(
                                f"**Assistant:** {message.content}"
                            )

        finally:

            # -------------------------------------------------
            # Delete temporary PDF
            # -------------------------------------------------

            if os.path.exists(pdf_path):
                os.unlink(pdf_path)
