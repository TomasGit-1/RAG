from langchain_huggingface import HuggingFaceEmbeddings
from load_documents import chunks

# Inicializar modelo de embeddings
model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Extraer el texto de cada chunk
texts = [chunk.page_content for chunk in chunks]

# Convertir textos en vectores
vectors = model.embed_documents(texts)

# Mostrar resultados
print(f"Total de vectores: {len(vectors)}")
print(f"Dimensiones: {len(vectors[0])}")
print(f"Primeros 10 valores: {vectors[0][:10]}")
