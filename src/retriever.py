from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from src.embeddings import get_embeddings

load_dotenv()

def load_store():

    embedding_model = get_embeddings()
    
    try:
        if Path("faiss_index").exists():

            vector_store = FAISS.load_local(
                "faiss_index",
                embedding_model,
                allow_dangerous_deserialization=True
            )

            return vector_store
        else: 
            loader = PyPDFLoader('C:/Users/SURAJ SAHANI/Desktop/production_code_rag/data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND_removed.pdf')
            docs = loader.load() 
            splitter = RecursiveCharacterTextSplitter(
                chunk_size = 1000, 
                chunk_overlap = 150
            )
            chunks = splitter.split_documents(docs)
            vector_store = FAISS.from_documents(chunks, embedding_model)

    except Exception as e:
        print(e)


def build_retriever():

    return load_store().as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

if __name__ == "__main__": 
    retriever = build_retriever()

    results = retriever.invoke(
        "What is caffeine"
    )

    for r in results:

        print("Page:", r.metadata.get("page"))
        print(r.page_content)
        print("-" * 50)
