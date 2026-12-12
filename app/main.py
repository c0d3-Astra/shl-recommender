"""FastAPI service: GET /health and POST /chat."""

import logging
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agent import Agent
from app.catalog import Catalog

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="SHL Assessment Recommender")
agent = Agent(Catalog())  # loads the local JSON only; no network calls at startup


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    messages = [m.model_dump() for m in request.messages]
    if messages[-1]["role"] != "user":
        return ChatResponse(reply="Please send your question as a user message.", recommendations=[], end_of_conversation=False)
    return ChatResponse(**agent.respond(messages))
