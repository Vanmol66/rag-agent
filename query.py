import os

from dotenv import load_dotenv
import google.generativeai as genai

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

genai.configure(
    api_key=os.getenv("GOOGLE_API_KEY")
)

model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

def ask_question(question):

    docs = vector_db.similarity_search(
        question,
        k=3
    )

    print("\n========== RETRIEVED CHUNKS ==========\n")

    for i, doc in enumerate(docs):
        print(f"\nChunk {i+1}:")
        print(doc.page_content)
        print("\n" + "="*60)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a helpful college assistant.

Answer ONLY from the context.

If answer does not exist say:

"I could not find that information."

CONTEXT:

{context}

QUESTION:

{question}
"""

    response = model.generate_content(
        prompt
    )

    return response.text

if __name__ == "__main__":

    while True:

        question = input("\nAsk Question: ")

        if question.lower() == "exit":
            break

        answer = ask_question(question)

        print("\n")
        print(answer)