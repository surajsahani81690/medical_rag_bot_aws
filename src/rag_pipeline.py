from src.retriever import build_retriever
from src.generator import generate

def main(user_query: str): 
    query = user_query 
    retriever = build_retriever() 

    context = retriever.invoke(query)
    combined = [doc.page_content for doc in context]

    result = generate(query, combined)

    return result


if __name__ == "__main__": 
    result = main("What is caffenie")
    print(result)