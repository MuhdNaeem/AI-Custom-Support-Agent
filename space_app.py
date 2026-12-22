"""Hugging Face Spaces (ZeroGPU Gradio SDK) entrypoint serving FastAPI + Gradio on port 7860."""

import os
import subprocess
import sys

os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")

# Seed database and ingest policy knowledge base once on cold start
try:
    subprocess.run([sys.executable, "-m", "app.seed"], check=False)
except Exception as exc:
    print(f"Seed skipped: {exc}", flush=True)

subprocess.run([sys.executable, "-m", "app.rag.ingest"], check=True)

import gradio as gr
import spaces

from app.main import app as fastapi_app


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
    # Attach FastAPI backend routes directly onto Gradio's internal FastAPI app
    # so ZeroGPU detects @spaces.GPU during demo.launch() on a single port (7860).
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        prevent_thread_lock=True,
    )
    # Prepend all FastAPI routes (/api/*, /health, /docs, /openapi.json) BEFORE
    # Gradio's catch-all so the React 19 UI receives real FastAPI JSON responses.
    if getattr(demo, "app", None) is not None:
        api_routes = [r for r in fastapi_app.routes if getattr(r, "path", "") != "/"]
        demo.app.router.routes[:0] = api_routes
        demo.app.openapi_schema = None
        # Ensure SQLite DB tables and seed data exist
        try:
            from app.database import SessionLocal, init_db
            from app.seed import seed_database
            init_db()
            with SessionLocal() as _db:
                seed_database(_db)
        except Exception as exc:
            print(f"DB init notice: {exc}", flush=True)
    demo.block_thread()
