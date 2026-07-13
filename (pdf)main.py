from dotenv import load_dotenv 
from langchain_mistralai import ChatMistralAI 
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate


load_dotenv() 

data = PyPDFLoader(r"C:\PROJECTS\RAG Project\document loaders\syllabus.pdf")
docs = data.load()

template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a AI that summarizes the text."),
        ("human", "{data}")
    ]
)


model = ChatMistralAI(model="mistral-small-latest")

prompt = template.format_prompt(data=docs[0].page_content)

result = model.invoke(prompt) 
print(result.content)