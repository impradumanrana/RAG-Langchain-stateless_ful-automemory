# LOADING DATA - using langchain Loaders. 

#step1 - Load the data 

from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import TextSplitter, RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

DATA_DIR = Path("policies")
CHROMA_DIR = Path('chroma_db')
COLLECTION_NAME="policy_docs"



loader = DirectoryLoader(
    path=DATA_DIR,
    glob="*.md",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"} )


docs = loader.load()

print(f"loaded {len(docs)} documents.")


#Step - 2 Split Documents into CHunks 
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500, 
    chunk_overlap=80,
    add_start_index=True
)

chunks = text_splitter.split_documents(docs)

print(f'Original document: {len(docs)}')
print(f'Generated Chunks: {len(chunks)}')

# Step-3 Create Embeddings for chunks

#Step 4 - Store these Embeddigs into Chroma DB
embedding_model = 'text-embedding-3-small'

embeddings = OpenAIEmbeddings(model=embedding_model)


#create Vector store 
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR)
)

ids = vector_store.add_documents(documents=chunks)


print("Ingested Data Successfully in Chroma DB.")

