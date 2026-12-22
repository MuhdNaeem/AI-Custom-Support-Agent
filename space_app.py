"""Hugging Face Spaces (ZeroGPU Gradio SDK) entrypoint serving FastAPI + Gradio."""

import os
import subprocess
import sys

os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("EMBEDDING_DEVICE", "cpu")

# Seed database and ingest policy knowledge base once on cold start
try:
    subprocess.run([sys.executable, "-m", "app.seed"], check=False)
except Exception as exc:
    print(f"Seed skipped: {exc}", flush=True)

subprocess.run([sys.executable, "-m", "app.rag.ingest"], check=True)

import gradio as gr
import gradio.routes as gr_routes
import spaces

from app.database import SessionLocal, init_db
from app.main import app as fastapi_app
from app.seed import seed_database

# Ensure SQLite DB tables and seed data exist
init_db()
with SessionLocal() as _db:
    seed_database(_db)

# Hook Gradio's App.create_app so FastAPI routes (/api/*, /health, /docs, /openapi.json)
# are registered BEFORE Gradio's SPA catch-all route.
_orig_create_app = gr_routes.App.create_app


def _patched_create_app(*args, **kwargs):
    app_instance = _orig_create_app(*args, **kwargs)
    # Gradio 5 SSR forwards /gradio_api/* directly to Python FastAPI, bypassing the SPA.
    app_instance.mount("/gradio_api/backend", fastapi_app)
    print("Mounted FastAPI backend at /gradio_api/backend", flush=True)
    return app_instance


gr_routes.App.create_app = _patched_create_app


@spaces.GPU
def _gpu_ping() -> str:
    return "Backend ready"


with gr.Blocks(title="AI Customer Support Agent API") as demo:
    gr.Markdown(
        "# AI Customer Support Agent — Backend API\n"
        "Hosts the **FastAPI + LangGraph + ChromaDB** backend.\n\n"
        "- Health check: `/health`\n"
        "- OpenAPI docs: `/docs`\n"
        "- Live React 19 UI: https://ai-support-agent-ui.vercel.app\n"
    )
    ping_btn = gr.Button("Check Backend Status")
    ping_out = gr.Textbox(label="Status", interactive=False)
    ping_btn.click(fn=_gpu_ping, outputs=ping_out)


if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
