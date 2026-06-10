from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter


data = PyPDFLoader("splitters/GRU.pdf")
docs = data.load()


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 10
)


chunks = splitter.split_documents(docs)

# print(len(chunks))
# print(chunks[0])

print(chunks[0].page_content)



# for i in chunks:
#     print(i.page_content)
#     print("")
#     print("")
#     print("")
