from operator import itemgetter

from dotenv import load_dotenv
import retriever as retriever_module

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

load_dotenv()

template = """
Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know.
Use three sentences maximum and keep the answer concise.

Context: {context}

Question: {question}

Answer:
"""
prompt = PromptTemplate.from_template(template)


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def response_text(content):
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return str(content)


def build_rag_chain():
    document_retriever = retriever_module.create_retriever()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    return (
        RunnablePassthrough.assign(
            retrieved_docs=itemgetter("question") | document_retriever
        )
        | RunnablePassthrough.assign(
            context=RunnableLambda(lambda values: format_docs(values["retrieved_docs"]))
        )
        | RunnablePassthrough.assign(answer=prompt | llm)
    )


def main():
    rag_chain = build_rag_chain()

    print("\n--- PDF Chatbot Initialized ---")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        user_question = input("\nYour Question: ")

        if user_question.lower() in ["exit", "quit"]:
            print("Shutting down chatbot. Goodbye!")
            break

        print("let me check...")
        result = rag_chain.invoke({"question": user_question})
        print("here you go...")
        print(f"Answer: {response_text(result['answer'].content)}")


if __name__ == "__main__":
    main()
