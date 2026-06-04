from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunks():
    print("Loading PDF document...")
    loader = PyPDFLoader("TechCorp_Official_Employee_Handbook.pdf")
    document = loader.load()

    #print(document[0].page_content)

    # Chunk the document into smaller pieces
    print("Splitting document into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(document)
    return chunks
