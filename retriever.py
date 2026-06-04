import utils
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma

def create_retriever():
    print("Creating embeddings for the chunks...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
    print("Creating vector database...")
    chunks = utils.create_chunks()
    vector_db = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory="./chroma_db"
    )

    # Configure the database to act as a document retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 2})

    return retriever