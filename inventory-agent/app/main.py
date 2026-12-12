from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langgraph.types import Command

from app.graph import graph


# Initialize FastAPI
app = FastAPI(
    title="Inventory Agent API",
    description="Agentic AI Inventory System using LangGraph and MCP",
    version="1.0.0"
)


# ----------------------------------------
# Request Models
# ----------------------------------------

class ChatRequest(BaseModel):
    query: str
    thread_id: str = Field(default="user_1", min_length=1)


class ApprovalRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: bool


# ----------------------------------------
# Home Endpoint
# ----------------------------------------

@app.get("/")
def home():
    return {
        "message": "Inventory Agent API is running",
        "status": "success"
    }


# ----------------------------------------
# Chat Endpoint
# ----------------------------------------

@app.post("/chat")
async def chat(request: ChatRequest):

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    # Send user message to LangGraph
    result = await graph.ainvoke(
        {
            "user_message": request.query
        },
        config=config
    )

    return result


# ----------------------------------------
# Human Approval Endpoint
# ----------------------------------------

@app.post("/approve")
async def approve(request: ApprovalRequest):

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    # Verify that the graph is waiting for approval
    state = await graph.aget_state(config)

    if not state.tasks or not any(
        task.interrupts for task in state.tasks
    ):
        raise HTTPException(
            status_code=400,
            detail="No pending approval for this thread."
        )

    # Resume the interrupted LangGraph workflow
    result = await graph.ainvoke(
        Command(resume=request.approved),
        config=config
    )

    return result


# ----------------------------------------
# Conversation State Endpoint
# ----------------------------------------

@app.get("/state/{thread_id}")
async def get_conversation_state(thread_id: str):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = await graph.aget_state(config)

    return {
        "thread_id": thread_id,
        "state": state.values,
        "has_pending_interrupt": any(
            task.interrupts for task in state.tasks
        )
    }