from fastapi import FastAPI
from pydantic import BaseModel, Field
from rag import preguntar

app = FastAPI(
    title="RAG API",
    description="Asistente inteligente de documentos",
    version="1.0.0"
)

class PreguntaRequest(BaseModel):
    pregunta: str = Field(min_length=1, max_length=1000)


@app.get("/")
def inicio():
    return {"status": "RAG funcionando"}


@app.post("/chat")
def chat(request: PreguntaRequest):
    respuesta = preguntar(request.pregunta)

    return {
        "pregunta": request.pregunta,
        "respuesta": respuesta
    }