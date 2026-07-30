import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from graph.graph import travel_graph
from knowledge.rag import add_uploaded_pdf, add_text
from knowledge.memory import clear_memory


# --- Constants ---
MAX_CONTEXT_MESSAGES = 20  # sliding window: send last 20 messages for context


# --- Page Config ---
st.set_page_config(
    page_title="AI Travel Safety Assistant",
    page_icon="🛡️",
    layout="wide",
)


# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = set()

if "travel_mode" not in st.session_state:
    st.session_state.travel_mode = "🧳 I'm planning a trip"


# --- Sidebar ---
with st.sidebar:
    st.header("🛡️ Travel Safety AI")
    st.caption("Powered by LLM + RAG + Long-Term Memory")

    st.divider()

    st.subheader("📋 Your Situation")
    travel_mode = st.radio(
        "What describes you right now?",
        ["🧳 I'm planning a trip", "📍 I'm already at my destination"],
        index=0 if st.session_state.travel_mode == "🧳 I'm planning a trip" else 1,
    )

    # Detect mode change and clear chat
    if travel_mode != st.session_state.travel_mode:
        st.session_state.travel_mode = travel_mode
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("📄 Upload Safety PDF")
    st.caption(
        "Upload government disaster guidelines, safety manuals, "
        "or any PDF with safety info. The AI will use RAG to answer from it."
    )

    uploaded_pdf = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        accept_multiple_files=False,
    )

    if uploaded_pdf and uploaded_pdf.name not in st.session_state.pdf_processed:
        with st.spinner(f"Processing {uploaded_pdf.name}..."):
            try:
                add_uploaded_pdf(uploaded_pdf)
                st.session_state.pdf_processed.add(uploaded_pdf.name)
                st.success(f"✅ {uploaded_pdf.name} processed and indexed!")
            except Exception as e:
                st.error(f"Error processing PDF: {e}")

    if st.session_state.pdf_processed:
        st.caption("**Indexed PDFs:**")
        for name in st.session_state.pdf_processed:
            st.caption(f"  • {name}")

    st.divider()

    st.subheader("📝 Paste Safety Text")
    st.caption(
        "Paste a government SMS, WhatsApp advisory, or any safety text. "
        "It will be indexed for RAG just like a PDF."
    )

    safety_text = st.text_area(
        "Paste safety text here",
        height=120,
        key="safety_text_input",
    )

    if st.button("📥 Index Text", use_container_width=True) and safety_text.strip():
        with st.spinner("Indexing text..."):
            try:
                add_text(safety_text.strip(), source="pasted_text")
                st.success("✅ Text indexed successfully!")
            except Exception as e:
                st.error(f"Error indexing text: {e}")

    st.divider()

    if st.button("🗑️ Clear Chat & Memory", use_container_width=True):
        st.session_state.messages = []
        try:
            clear_memory()
        except Exception:
            pass
        st.rerun()


# --- Main Chat Area ---
st.title("🛡️ AI Travel Safety Assistant")

# Show mode-specific banner
if st.session_state.travel_mode == "🧳 I'm planning a trip":
    st.info(
        "🧳 **Planning Mode** — Tell me where you want to go. "
        "I'll check for disasters, weather, and safety conditions before you travel."
    )
    placeholder_text = "Where are you planning to go? e.g., 'I want to visit Manali'"
else:
    st.warning(
        "📍 **At Destination Mode** — Tell me your current location. "
        "I'll monitor conditions and help with emergency info. "
        "Upload a safety PDF in the sidebar for detailed guidelines."
    )
    placeholder_text = "Where are you right now? e.g., 'I am currently in Manali'"

# Display chat history
for msg in st.session_state.messages:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input(placeholder_text):

    # Add travel mode context
    if st.session_state.travel_mode == "🧳 I'm planning a trip":
        mode_context = "[User is PLANNING a trip] "
    else:
        mode_context = "[User is ALREADY at their destination — prioritize immediate safety] "

    enriched_query = mode_context + user_input

    # Display user message (show original, not the enriched version)
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Build LangChain message history with sliding window
    # Only send the last MAX_CONTEXT_MESSAGES messages for context
    recent_messages = st.session_state.messages[-(MAX_CONTEXT_MESSAGES + 1):]  # +1 to include current

    lc_messages = []
    for msg in recent_messages[:-1]:  # all except current
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        else:
            lc_messages.append(AIMessage(content=msg["content"]))

    # Add current message with travel mode context
    lc_messages.append(HumanMessage(content=enriched_query))

    # Run the agent graph
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = travel_graph.invoke({"messages": lc_messages})

                # Extract the last AI message from the result
                ai_response = None
                for msg in reversed(result["messages"]):
                    if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                        ai_response = msg.content
                        break

                if ai_response is None:
                    ai_response = "I'm sorry, I couldn't generate a response. Please try again."

                st.markdown(ai_response)

                st.session_state.messages.append(
                    {"role": "assistant", "content": ai_response}
                )

            except Exception as e:
                error_msg = f"An error occurred: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )