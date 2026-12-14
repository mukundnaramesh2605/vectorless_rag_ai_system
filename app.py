import hashlib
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

    if uploaded_file is not None and query.strip() != "":

        # Save uploaded PDF, named by content so uploads never overwrite each other
        os.makedirs("data", exist_ok=True)
        data = uploaded_file.getvalue()
        pdf_path = f"data/{hashlib.sha256(data).hexdigest()[:16]}.pdf"

        with open(pdf_path, "wb") as f:
            f.write(data)

        try:
            with st.spinner("Running Vectorless Retrieval..."):

                result = run_vectorless_rag(
                    pdf_path,
                    query.strip()
                )

        except Exception as error:
            st.error(f"{type(error).__name__}: {error}")
            st.stop()

        # =========================
        # Retrieval Reasoning
        # =========================

        st.subheader("🧠 Retrieval Reasoning")

        st.code(result["reasoning"], wrap_lines=True)

        # =========================
        # Retrieved Nodes
        # =========================

        st.subheader("🌳 Retrieved Nodes")

        for node in result["nodes"]:

            st.markdown(f"""
## ✅ {node['title']}

**📄 Pages:** {node['page']}–{node['end_page']}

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