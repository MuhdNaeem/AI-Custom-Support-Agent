"""Hugging Face Spaces (free Gradio SDK) entrypoint mounting the FastAPI backend."""

import os
import subprocess
import sys

os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")

# Seed database and ingest policy knowledge base once on cold start
try:
    subprocess.run([sys.executable, "-m", "app.seed"], check=False)
except Exception:
    pass
subprocess.run([sys.executable, "-m", "app.rag.ingest"], check=True)

import gradio as gr
from app.main import app as fastapi_app

with gr.Blocks(title="AI Customer Support Agent API") as info_ui:
    gr.Markdown(
        "# AI Customer Support Agent — Backend API\n"
        "This free Hugging Face Space hosts the **FastAPI + LangGraph + ChromaDB** backend.\n\n"
        "- Health check: `/health`\n"
        "- OpenAPI docs: `/docs`\n"
        "- Live React 19 UI: https://ai-support-agent-ui.vercel.app\n"
    )

# Mount the small status UI at /status while keeping all FastAPI routes (/api/*, /health, /docs) intact
app = gr.mount_gradio_app(fastapi_app, info_ui, path="/status")
demo = info_ui

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(fastapi_app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
