import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import chat_app

# Initialize App
app = FastAPI(
    title="MIRA - Multi-Modal Information Retrieval Assistant",
    description="Multi-Modal RAG API for chatting with PDF documents (Text, Tables, Images, Formulas)",
    version="1.0"
)

# --- Request/Response Models ---
class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []

# --- Endpoints ---

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Accepts a query, searches the vector database, and returns an answer.
    """
    try:
        query_vector = chat_app.get_embedding(request.query)
        contexts = chat_app.retrieve_context(query_vector, query_text=request.query)
        
        if not contexts:
            return ChatResponse(
                answer="I couldn't find relevant information in the document based on your query.",
                sources=[]
            )
            
        answer = chat_app.generate_answer(request.query, contexts)
        
        return ChatResponse(
            answer=answer,
            sources=contexts 
        )

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- Run Server ---
if __name__ == "__main__":
    print("Starting Server...")
    print("👉 Open UI at: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)