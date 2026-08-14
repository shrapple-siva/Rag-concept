# Rag-concept
# I had built an website by using the Rag  Retrieval-Augmented Generation (RAG) concept by implementing it in the google colab and the code has been provided below 
# 1. Install everything
!pip install langchain langchain-community langchain-groq langchain-text-splitters sentence-transformers faiss-cpu pypdf fastapi uvicorn pyngrok nest-asyncio -q

# 2. Groq key
import os
os.environ["GROQ_API_KEY"] = "***hidden***"

# 3. Upload PDF fresh
from google.colab import files
uploaded = files.upload()[]
pdf_filename = list(uploaded.keys())[0]
print("Uploaded file:/content/Introduction_to_AI (2).pdf", pdf_filename)

# 4. Load PDF
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader(pdf_filename)
docs = loader.load()
print(f"Loaded {len(docs)} pages")

# 5. Chunk
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# 6. Embeddings + vector store
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
print("Vector store created")

# 7. Retriever + LLM
from langchain_groq import ChatGroq
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

print("RAG chain components ready!")

from pyngrok import ngrok
ngrok.set_auth_token("3HtOIXXKvvYcz73TX4u9wHWkVo3_5qfgEMCYrJTMKNPjEHydj")
public_url = ngrok.connect(8000)
print("3HtOIXXKvvYcz73TX4u9wHWkVo3_5qfgEMCYrJTMKNPjEHydj:", public_url)

import nest_asyncio
nest_asyncio.apply()
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Query(BaseModel):
    question: str

@app.post("/ask")
def ask_question(query: Query):
    # llm and retriever are expected to be defined from the previous setup cell (R4pqa_kxYHOS)
    relevant_docs = retriever.invoke(query.question)
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    prompt = f"""Answer the question based only on the following context.
If the answer isn't in the context, say you don't know.

Context:
{context}

Question: {query.question}

Answer:"""
    response = llm.invoke(prompt)
    return {"answer": response.content}

print("FastAPI app defined and ready to serve.")

config = uvicorn.Config(app, host="0.0.0.0", port=8000)
server = uvicorn.Server(config)
await server.serve()

from pyngrok import ngrok
ngrok.set_auth_token("3HtOIXXKvvYcz73TX4u9wHWkVo3_5qfgEMCYrJTMKNPjEHydj")
public_url = ngrok.connect(8000)
print("YOUR URL:https://postal-lavender-deprecate.ngrok-free.dev", public_url)

import threading
import uvicorn
import time

def run_server():
    uvicorn.run(app, host="0.0.0.0", port=8000)

server_thread = threading.Thread(target=run_server, daemon=True)
server_thread.start()

time.sleep(3)  # give the server a moment to boot up
print("FastAPI server running in background on port 8000")

from pyngrok import ngrok

ngrok.set_auth_token("YOUR_TOKEN")
public_url = ngrok.connect(8000)
print("YOUR URL:https://postal-lavender-deprecate.ngrok-free.dev", public_url)

ngrok.kill()

