import os
import shutil
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from App.workflows.legal_workflow import workflow
from App.services.chat_memory import ChatMemory
from App.services.rag_service import RAGService
from pathlib import Path
from fastapi import HTTPException
from uuid import uuid4

# ---------------------------------------------------------
# Request Model
# ---------------------------------------------------------
class QueryRequest(BaseModel):
    query: str

# ---------------------------------------------------------
# Initialize Memory & RAG Services
# ---------------------------------------------------------
chat_memory = ChatMemory()
rag_service = RAGService()


# ---------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------
app = FastAPI(
    title="AI Legal Assistant API",
    version="0.1.0",
    description="API for AI Legal Assistant for Indian Laws"
)


# ---------------------------------------------------------
# Root & Health Endpoints
# ---------------------------------------------------------
@app.get("/")
def root() -> dict:
    return {"message": "The AI Legal Assistant API is live......"}


@app.get("/health")
def health_check() -> dict:
    return {"status": "running", "vector_database_loaded": rag_service.vector_store is not None}


# ---------------------------------------------------------
# CRUD Section
# ---------------------------------------------------------
data = set()

@app.post("/add-item")
def add_new_item(item: str) -> dict:
    data.add(item)
    return {"message": f"{item} successfully added to the database"}

@app.get("/display-all-items")
def display_all_items() -> dict:
    return {"message": f"Following items are in the database: {data}"}

@app.get("/verify-item/{item_name}")
def verify_item(item_name: str) -> dict:
    if item_name in data:
        return {"message": f"{item_name} is present in the database"}
    return {"message": f"{item_name} is not present in the database"}

@app.put("/update_item")
def update_item(existing_item: str, new_item: str) -> dict:
    if existing_item not in data:
        return {"message": f"{existing_item} is not present in the database"}
    data.remove(existing_item)
    data.add(new_item)
    return {"message": f"{existing_item} has been updated to {new_item}"}

@app.delete("/delete-item")
def delete_item(item: str) -> dict:
    if item not in data:
        return {"message": f"{item} is not present in the database"}
    data.remove(item)
    return {"message": f"{item} has been deleted from the database"}

@app.delete("/delete-all-items")
def delete_all_items() -> dict:
    data.clear()
    return {"message": "All items have been deleted from the database"}



# ---------------------------------------------------------
# Document Upload & Ingestion Endpoint
# ---------------------------------------------------------

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):

    try:
        # Validate filename
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed."
            )

        # Read uploaded file
        content = await file.read()

        # Validate file size
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File size exceeds 10 MB."
            )

        # Validate PDF format
        if not content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        # Create upload directory
        project_root = Path(__file__).resolve().parents[1]
        upload_dir = project_root / "data" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique filename
        safe_name = f"{uuid4().hex}.pdf"
        file_path = upload_dir / safe_name

        # Save uploaded PDF
        with open(file_path, "wb") as f:
            f.write(content)

        # Ingest document into FAISS
        result = rag_service.process_and_create_embeddings(
            str(file_path)
        )

        if result.get("status") == "success":
            return {
                "status": "success",
                "message": (
                    f"Successfully ingested {file.filename}. "
                    f"{result['total_chunks']} chunks added."
                ),
                "filename": file.filename,
                "total_chunks": result["total_chunks"]
            }

        return {
            "status": "error",
            "message": result.get(
                "message",
                "Document ingestion failed."
            )
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document ingestion failed: {str(e)}"
        )


# ---------------------------------------------------------
# AI Legal Workflow Endpoint
# ---------------------------------------------------------
@app.post("/execute-workflow")
def process_workflow(request: QueryRequest):
    try:
        query = request.query.strip()
        if not query:
            return {
                "answer": "",
                "sources": [],
                "status": "error",
                "message": "Query cannot be empty."
            }

        context = chat_memory.get_context()
        if context:
            full_prompt = (
                "Here is our recent conversation history:\n"
                f"{context}\n\n"
                "Now, please answer this follow-up question "
                f"based on Indian Law: {query}"
            )
        else:
            full_prompt = query

        result = workflow.invoke({
            "messages": [
                HumanMessage(content=full_prompt)
            ]
        })

        final_answer = result["messages"][-1].content
        chat_memory.add(question=query, answer=final_answer)

        return {
            "answer": final_answer,
            "sources": [],
            "status": "success"
        }

    except Exception: raise HTTPException(status_code=500, detail="An error occurred while processing the workflow.")


# ---------------------------------------------------------
# Clear Chat Memory Endpoint
# ---------------------------------------------------------
@app.post("/clear-memory")
def clear_memory():
    chat_memory.clear()
    return {"message": "Conversation history has been successfully cleared."}