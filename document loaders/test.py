from langchain_community.document_loaders import TextLoader

from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator = "",
    chunk_size = 10,
    chunk_overlap = 1
)


data = TextLoader(r"C:\PROJECTS\RAG Project\document loaders\notes2.txt")
docs = data.load()

chunks = splitter.split_documents(docs)

#[( metadata, Pagecontent )]

#print(docs[0].page_content)
#print(len(docs))

#print(len(chunks))

for i in chunks:
    print(i.page_content)
    print()
    print()
    print()
    