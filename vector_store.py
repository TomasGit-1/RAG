from langchain_community.vectorstores import FAISS
from embeddings import model, vectors, texts
from load_documents import chunks

# Crear el índice vectorial
vector_store = FAISS.from_embeddings(
    text_embeddings=list(zip(texts, vectors)),
    embedding=model,
    metadatas=[chunk.metadata for chunk in chunks]
)

# Guardar el índice localmente
vector_store.save_local("faiss_index")

# Realizar una búsqueda semántica
query = "¿Cuánto dinero tiene asignado el proyecto Orion?"

results = vector_store.similarity_search(query, k=2)

# Mostrar resultados
for i, document in enumerate(results):
    print(f"\nResultado {i + 1}")
    print(document.page_content)
    print(document.metadata)