import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import HumanMessage,AIMessage

load_dotenv()

# ---------------------------
# 1. Embeddings model
# ---------------------------
embedding_model = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
# ---------------------------
# 2. Sample docs (replace later with your own data)
# ---------------------------
# Load TXT files

txt_folder = "./docs_txt"
txt_docs = []
for file_name in os.listdir(txt_folder):
    if file_name.endswith(".txt"):
        loader = TextLoader(os.path.join(txt_folder, file_name))
        txt_docs.extend(loader.load())

# Load PDF files
pdf_folder = "./docs_pdf"
pdf_docs = []
for file_name in os.listdir(pdf_folder):
    if file_name.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(pdf_folder, file_name))
        pdf_docs.extend(loader.load())

# Combine all docs
docs = txt_docs + pdf_docs

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(docs)

# ---------------------------
# 3. Create vectorstore
# ---------------------------
vectorstore = Chroma.from_documents(docs, embedding=embedding_model, persist_directory="./chroma_db")

# Retriever
retriever = vectorstore.as_retriever()

# ---------------------------
# 4. LLM
# ---------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

# ---------------------------
# 5. RAG Function
# ---------------------------


def rag_answer(query: str):
    relevant_docs = retriever.get_relevant_documents(query)
    if not relevant_docs:
        return "No relevant docs found."
    
    context = "\n".join([doc.page_content for doc in relevant_docs])
    
    # Pass as HumanMessage
    llm_response = llm.invoke([HumanMessage(content=f"Answer the query based on the context below:\n\nContext:\n{context}\n\nQuery:\n{query}")])
    
    # Extract string content
    # llm_response could be a list of AIMessage objects, take the first one's content
    if isinstance(llm_response, list):
        return llm_response[0].content
    return llm_response.content
