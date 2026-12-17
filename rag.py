from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# Modelo de embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Cargar el índice generado previamente
vector_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Modelo generativo
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

def preguntar(pregunta):
    # Recuperar información relevante
    documentos = vector_store.similarity_search(
        pregunta,
        k=2
    )

    contexto = "\n\n".join(
        doc.page_content for doc in documentos
    )

    # Construir el prompt
    prompt = f"""
    Eres un asistente de consultas empresariales.

    Responde únicamente utilizando el contexto proporcionado.
    Si la información no está disponible, responde:
    "No tengo información suficiente para responder."

    Contexto:
    {contexto}

    Pregunta:
    {pregunta}
    """

    respuesta = llm.invoke(prompt)

    return respuesta.content


if __name__ == "__main__":
    while True:
        pregunta = input("\nPregunta: ")

        if pregunta.lower() == "salir":
            break

        print("\nRespuesta:", preguntar(pregunta))