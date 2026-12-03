import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.chat import ChatRequest, ChatResponse, answer_chat
from backend.config import ADAPTER_DIR, DEPLOYMENT_ENV, MODEL_NAME
from backend.inference import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model(ADAPTER_DIR)
    yield


app = FastAPI(title="Digital Stefan API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": load_model.cache_info().currsize > 0,
        "model_name": MODEL_NAME,
        "adapter_dir": ADAPTER_DIR,
        "deployment_env": DEPLOYMENT_ENV,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    return answer_chat(request)
