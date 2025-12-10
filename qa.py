import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# Load environment variables (.env should contain GROQ_API_KEY)
load_dotenv()

# Local embeddings (HuggingFace - free)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# LLM via Groq (free API, using a current model)
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",   # if this errors, try "llama-3.1-8b-instant"
    temperature=0.7,
)

# Load the saved FAISS index created by ingest.py
vectorstore = FAISS.load_local(
    "notes_db",
    embeddings,
    allow_dangerous_deserialization=True,
)

# Create a retriever that finds top 5 most relevant chunks
retriever = vectorstore.as_retriever(k=5)

# Prompt telling the model to use ONLY retrieved context
prompt_template = """Use ONLY the following context to answer the question. 
If the answer is not in the context, say "I don't know based on your notes."

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"],
)

# Build the QA chain: retriever → prompt → LLM → answer
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
)

# Interactive chat loop
print("=" * 60)
print("AI NOTES SEARCH ENGINE (Groq + HuggingFace)")
print("=" * 60)
print("Ask questions about your notes!")
print("Type 'exit' to quit.\n")

while True:
    question = input("Ask a question: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        print("Please enter a question.\n")
        continue

    print("\nSearching your notes...\n")
    # Use the new invoke API; RetrievalQA expects {"query": "..."}
    result = qa_chain.invoke({"query": question})
    print(f"Answer: {result['result']}\n")
    print("-" * 60 + "\n")
