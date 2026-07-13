from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.documents import Document

load_dotenv()


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    persist_directory="chroma-db",
    embedding_function = embedding_model
)

result = vectorstore.similarity_search(
    "What is Deep Learning?",
    k=2
) 

print("=== Similarity Search Results ===\n")

for r in result:
    print(r.page_content)
    print(r.metadata)
    print("-" * 50)

retriever = vectorstore.as_retriever()

docs = retriever.invoke("Explain Neural Networks")

print("\n=== Retriever Results ===\n")

for d in docs:
    print(d.page_content)
    print(d.metadata)
    print("-" * 50)
 