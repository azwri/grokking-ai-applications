import os
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage
import streamlit as st


load_dotenv(override=True)

API_KEY = os.getenv('OPENROUTER_API_KEY')
MODEL = 'nvidia/nemotron-3.5-super-vl:free'

llm = ChatOpenRouter(model=MODEL)
system_msg = SystemMessage(content='Answer in 5 words only. NO MORE!')


def chat_loop(user_input: str) -> None:
    try:
        while True:
            response = llm.invoke([
                system_msg, HumanMessage(content=user_input)
            ])
            return response.content or ''
    except KeyboardInterrupt:
        print('\nGoodbye!')


def main():
    st.title("Simple Chat")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask... "):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        response = chat_loop(user_input=prompt)
        with st.chat_message('assistant'):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
            
if __name__ == '__main__':
    main()