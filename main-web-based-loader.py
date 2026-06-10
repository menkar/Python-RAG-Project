from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

url = "https://www.apple.com/in/macbook-pro/"

data = WebBaseLoader(url)
docs = data.load()

print(len(docs))

#docs = data.load()


template = ChatPromptTemplate.from_messages(
    [("system", "You are a AI that summarizes the text"), 
     
     ("human", "{data}")]
)

model = ChatMistralAI(model = "mistral-small-2506")

prompt = template.format_messages(data = docs[0].page_content)

response = model.invoke(prompt)

print(response.content)