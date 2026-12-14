import os

import streamlit as st

from rag_pipeline import run_vectorless_rag

st.set_page_config(
    page_title="Vectorless RAG System",
    layout="wide"
)

st.title("Vectorless RAG AI System")

st.markdown("""
### This system performs:
- reasoning-based retrieval
- structure-aware navigation
- vectorless document understanding
""")

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

# User Query
query = st.text_input(
    "Ask your question"
)

# Run Button
if st.button("Run Vectorless RAG"):

    if uploaded_file is not None and query != "":

        # Save uploaded PDF
        os.makedirs("data", exist_ok=True)
        pdf_path = f"data/{uploaded_file.name}"

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Running Vectorless Retrieval..."):

            result = run_vectorless_rag(
                pdf_path,
                query
            )

        # =========================
        # Retrieval Reasoning
        # =========================

        st.subheader("🧠 Retrieval Reasoning")

        st.code(result["reasoning"])

        # =========================
        # Retrieved Nodes
        # =========================

        st.subheader("🌳 Retrieved Nodes")

        for node in result["nodes"]:

            st.markdown(f"""
## ✅ {node['title']}

**📄 Page:** {node['page']}

{node['metadata']}
""")

            st.divider()

        # =========================
        # Final Answer
        # =========================

        st.subheader("⚡ Final AI Answer")

        st.write(result["answer"])

    else:
        st.warning("Please upload a PDF and enter your question.")