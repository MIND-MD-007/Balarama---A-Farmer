import streamlit as st
from datetime import datetime
from balarama_app.llm import query_llama, stream_llama
from balarama_app.memory import ChatMemory
from balarama_app.persona import BASIS_PERSONA

# Initialize session state
if "chat_memory" not in st.session_state:
    st.session_state.chat_memory = ChatMemory()
if "thinking" not in st.session_state:
    st.session_state.thinking = False

def set_page_config():
    """Configure Streamlit page settings"""
    st.set_page_config(
        page_title="Balarama - Your Farming Assistant",
        page_icon="🌾",
        layout="wide"
    )

def display_header():
    """Display application header"""
    st.markdown("""
        <h1 style='text-align: center'>🌾 Balarama</h1>
        <h3 style='text-align: center'>Your AI Farming Assistant</h3>
    """, unsafe_allow_html=True)

def handle_user_input():
    """Process user input and generate response"""
    col1, col2 = st.columns([6, 1])
    
    with col1:
        query = st.text_input(
            "Ask about farming...",
            key="user_input",
            disabled=st.session_state.thinking,
            placeholder="Type your farming question here..."
        )
    
    with col2:
        send_button = st.button(
            "🌿 Ask" if not st.session_state.thinking else "⏳ Wait...",
            use_container_width=True,
            disabled=st.session_state.thinking
        )

    if (send_button or query) and not st.session_state.thinking and query.strip():
        st.session_state.thinking = True
        process_query(query.strip())
        st.session_state.thinking = False

def process_query(query: str):
    """Process user query and display response"""
    st.session_state.chat_memory.add("user", query)
    
    messages = [{"role": "system", "content": BASIS_PERSONA}]
    messages.extend(st.session_state.chat_memory.get_recent_context(3))
    
    with st.chat_message("assistant"):
        response_container = st.empty()
        response_text = ""
        for token in stream_llama(messages):
            response_text += token
            response_container.markdown(response_text)
        st.session_state.chat_memory.add("assistant", response_text)

def main():
    """Main application entry point"""
    set_page_config()
    display_header()
    
    with st.container():
        st.markdown("""
            <div class="chat-container">
        """, unsafe_allow_html=True)
        
        for msg in st.session_state.chat_memory.get_history():
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        
        st.markdown("</div>", unsafe_allow_html=True)
        
    handle_user_input()

if __name__ == "__main__":
    main()
