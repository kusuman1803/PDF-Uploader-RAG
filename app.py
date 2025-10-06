import streamlit as st
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Streamlit App Layout
st.set_page_config(page_title="PDF Q&A with Chat History", page_icon="📄", layout="wide")
st.title("📄 Conversational RAG with PDF Upload & Chat History")
st.write("Upload a PDF and chat with its content. Your chat history will be remembered per session.")

# Sidebar: Groq API Key and Session ID
with st.sidebar:
    st.header("🔑 Groq API Settings")
    api_key = st.text_input("Enter your Groq API Key", type="password")
    session_id = st.text_input("Session ID", value="default_session")
    st.markdown("---")

# Main app
if api_key:
    llm = ChatGroq(api_key=api_key, model="Gemma2-9b-It")

    if "store" not in st.session_state:
        st.session_state.store = {}

    # Upload PDFs
    uploaded_files = st.file_uploader("📂 Upload PDF(s)", type="pdf", accept_multiple_files=True)

    if uploaded_files:
        documents = []
        for uploaded_file in uploaded_files:
            temp_pdf = f"./temp.pdf"
            with open(temp_pdf, "wb") as file:
                file.write(uploaded_file.getvalue())

            loader = PyPDFLoader(temp_pdf)
            docs = loader.load()
            documents.extend(docs)

        # Split and Create Embeddings
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(splits, embeddings)
        retriever = vectorstore.as_retriever()

        # Contextualize Question Prompt
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "rephrase the user question to be a standalone question "
            "which can be understood without the chat history. "
            "Do not answer the question, just reformulate it if needed; "
            "otherwise return it as it is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

        # QA Prompt
        system_prompt = (
            "You are a helpful AI assistant that helps people find information "
            "from their uploaded PDF documents. Use the following pieces of "
            "context to answer the question at the end. If you don't know the "
            "answer, just say you don't know. Do not make up an answer.\n\n"
            "{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        # Session chat history
        def get_session_history(session_id: str) -> BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
            return st.session_state.store[session_id]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain, get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        # Ask question section
        st.subheader("💬 Ask a question about your documents")
        user_input = st.text_input("Type your question here...", key="user_input")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}}
            )

            st.success("✅ Answer received!")
            st.write("**Assistant:**", response["answer"])
            st.markdown("**Chat History:**")
            for msg in session_history.messages:
                sender = "User" if msg.type == "human" else "Assistant"
                st.write(f"**{sender}:** {msg.content}")

else:
    st.warning("⚠️ Please enter your Groq API Key in the sidebar to continue.")
