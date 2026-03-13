from dotenv import load_dotenv
import streamlit as st

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI

# load env variables
load_dotenv()

# streamlit page setup
st.set_page_config(
    page_title="Chatbot",
    page_icon="🤖",
    layout="centered",
)

st.title("💬 Generative AI Chatbot")

# -------------------------
# Provider Selection
# -------------------------

provider = st.selectbox(
    "Select Provider",
    ["Groq", "Gemini"]
)

# Model selection based on provider
if provider == "Groq":
    model = st.selectbox(
        "Select Model",
        [
            "llama-3.1-8b-instant",
            "llama-3.3-70b-versatile"
        ]
    )
else:
    model = st.selectbox(
        "Select Model",
        [
            "gemini-2.5-pro",
            "gemini-2.5-flash"
        ]
    )

# -------------------------
# Initialize LLM
# -------------------------

def load_llm(provider, model):

    if provider == "Groq":
        return ChatGroq(
            model=model,
            temperature=0
        )

    if provider == "Gemini":
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=0
        )

llm = load_llm(provider, model)

# -------------------------
# Chat history
# -------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -------------------------
# Chat input
# -------------------------

user_prompt = st.chat_input("Ask Chatbot...")

if user_prompt:

    # show user message
    st.chat_message("user").markdown(user_prompt)

    st.session_state.chat_history.append(
        {"role": "user", "content": user_prompt}
    )

    # invoke model
    response = llm.invoke(
        [
            {"role": "system", "content": "You are a helpful assistant"},
            *st.session_state.chat_history
        ]
    )

    assistant_response = response.content

    st.session_state.chat_history.append(
        {"role": "assistant", "content": assistant_response}
    )

    with st.chat_message("assistant"):
        st.markdown(assistant_response)