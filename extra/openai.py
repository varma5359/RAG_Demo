import streamlit as st
from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client=Groq(api_key=os.getenv("GROQ_API_KEY"))
st.title("AI Chatbot")
if "messages" not in st.session_state:
    st.session_state.messages=[{"role":"system","content":"You are a helpful AI assistant"}]
for message in st.session_state.messages:
    if message["role"]!="system":
        with st.chat_message(message["role"]):
            st.write(message["content"])
user_input=st.chat_input("Ask something...")
if user_input:
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role":"user","content":user_input})
    response=client.chat.completions.create(model="llama-3.3-70b-versatile",messages=st.session_state.messages)
    answer=response.choices[0].message.content
    st.session_state.messages.append({"role":"assistant","content":answer})
    with st.chat_message("assistant"):
        st.write(answer)