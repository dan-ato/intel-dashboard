import streamlit as st
import pandas as pd
import chromadb
from chromadb.config import Settings
from openai import OpenAI
import uuid
import os
from dotenv import load_dotenv

load_dotenv()

# ---- Init ----
st.set_page_config(page_title="Intelligence Dashboard", layout="wide")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Chroma DB for notes & embeddings
chroma_client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory="./vectordb"))
collection = chroma_client.get_or_create_collection("notes", metadata={"hnsw:space": "cosine"})

# ---- Helper: Embeddings ----
def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=text
    )
    return response.data[0].embedding


# ---- Sidebar Navigation ----
st.sidebar.title("⚙️ Navigation")
page = st.sidebar.radio("Go to", ["Quick Notes", "Search Engine", "Task Engine", "Systems Map", "Data Inspector"])


# ============================================================
# -------------------- QUICK NOTES ----------------------------
# ============================================================
if page == "Quick Notes":
    st.title("📝 Rapid Capture Notes")
    st.write("Everything you write here gets embedded + stored. This is your second brain.")

    note_text = st.text_area("Write a note...", height=200)

    if st.button("Save Note"):
        if note_text.strip():
            vector = embed(note_text)
            doc_id = str(uuid.uuid4())

            collection.add(
                documents=[note_text],
                embeddings=[vector],
                ids=[doc_id]
            )

            st.success("Note saved + embedded.")
        else:
            st.warning("Empty note? I refuse.")

    st.divider()

    st.subheader("Current Notes in Database")
    df = pd.DataFrame({"id": collection.get()["ids"], "text": collection.get()["documents"]})
    st.dataframe(df, use_container_width=True)



# ============================================================
# -------------------- SEARCH ENGINE --------------------------
# ============================================================
if page == "Search Engine":
    st.title("🔍 Semantic Search + AI Synthesis")

    query = st.text_input("Search your knowledge base...")

    if st.button("Search"):
        if not query.strip():
            st.warning("Try using actual words.")
        else:
            query_vec = embed(query)
            results = collection.query(query_embeddings=[query_vec], n_results=5)

            st.subheader("Closest Notes")
            for doc in results["documents"][0]:
                st.markdown(f"• {doc}")

            # Synthesis
            st.subheader("AI Summary of Findings")
            joined = "\n".join(results["documents"][0])

            summary = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[
                    {"role": "system", "content": "Summarize the user's retrieved notes concisely."},
                    {"role": "user", "content": joined},
                ]
            ).choices[0].message["content"]

            st.write(summary)



# ============================================================
# -------------------- TASK ENGINE ----------------------------
# ============================================================
if page == "Task Engine":
    st.title("📦 Task Engine: AI-Powered Workflow Builder")

    task = st.text_input("Describe the task (e.g., 'Setup a solar warehouse audit workflow').")

    if st.button("Generate Workflow"):
        if not task.strip():
            st.warning("Enter a task, genius.")
        else:
            plan = client.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {"role": "system", "content": "Build workflows. Output numbered steps, tools, risks, and shortcuts."},
                    {"role": "user", "content": task}
                ]
            ).choices[0].message["content"]

            st.markdown(plan)



# ============================================================
# -------------------- SYSTEMS MAP ----------------------------
# ============================================================
if page == "Systems Map":
    st.title("🧠 Systems Mapping Sandbox")

    st.write("Define components, relationships, and let the AI explain the architecture.")

    col1, col2 = st.columns(2)

    with col1:
        system_text = st.text_area("List components (one per line):", height=250)

    with col2:
        relation_text = st.text_area("Describe relationships between components:", height=250)

    if st.button("Generate System Model"):
        combined = f"COMPONENTS:\n{system_text}\n\nRELATIONSHIPS:\n{relation_text}"

        analysis = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "Analyze system architecture. Output structured and insightful."},
                {"role": "user", "content": combined}
            ]
        ).choices[0].message["content"]

        st.markdown("### System Architecture Analysis")
        st.markdown(analysis)



# ============================================================
# -------------------- DATA INSPECTOR -------------------------
# ============================================================
if page == "Data Inspector":
    st.title("📊 Data Inspector")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df, use_container_width=True)

        if st.checkbox("Generate AI Analysis"):
            analysis = client.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {"role": "system", "content": "Analyze the dataset. Return insights, anomalies, distributions, and recommendations."},
                    {"role": "user", "content": df.to_csv(index=False)}
                ]
            ).choices[0].message["content"]

            st.write(analysis)
