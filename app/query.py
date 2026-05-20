from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

DB_PATH = "vectorstore"

def main():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    llm = OllamaLLM(model="mistral")  # or llama3

    query = input("Ask a question: ")

    docs = vectorstore.similarity_search(query, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)
    print("\nAnswer:\n")
    print(response)

if __name__ == "__main__":
    main()
