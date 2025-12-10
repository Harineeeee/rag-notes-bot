import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = []
data_folder = "data"

if not os.path.exists(data_folder):
    print(f"Creating {data_folder} folder. Please add your PDF or TXT files there.")
    os.makedirs(data_folder)
    exit()

for filename in os.listdir(data_folder):
    filepath = os.path.join(data_folder, filename)

    if filename.endswith(".pdf"):
        print(f"Loading PDF: {filename}")
        loader = PyPDFLoader(filepath)
        documents.extend(loader.load())

    elif filename.endswith(".txt"):
        print(f"Loading TXT: {filename}")
        loader = TextLoader(filepath)
        documents.extend(loader.load())

if not documents:
    print("No PDF or TXT files found in the data/ folder. Please add your notes.")
    exit()

print(f"\nTotal documents loaded: {len(documents)}")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

splits = text_splitter.split_documents(documents)
print(f"Total chunks created: {len(splits)}")

print("\nCreating vector embeddings and storing in FAISS (notes_db)...")
vectorstore = FAISS.from_documents(
    documents=splits,
    embedding=embeddings,
)

vectorstore.save_local("notes_db")
print("✓ Successfully created and saved notes_db/")
print("You can now run: python qa.py")
