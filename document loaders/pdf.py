from langchain_community.document_loaders import PyPDFLoader    
from langchain_text_splitters import TokenTextSplitter

from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader(r"C:\PROJECTS\RAG Project\document loaders\syllabus.pdf")
docs = data.load()

#print(docs[0].page_content)
#print(len(docs))
#print(docs[45])

#splitter = TokenTextSplitter(
#    chunk_size = 1000,
#    chunk_overlap=10
#)

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10
)


chunks = splitter.split_documents(docs)

print(len(chunks))
print(chunks[0].page_content)
