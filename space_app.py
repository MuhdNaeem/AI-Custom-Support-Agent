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
    # Attach all FastAPI routes (/api/*, /health, /docs, /openapi.json) onto
    # Gradio's actual running FastAPI app BEFORE its catch-all route.
    target_app = getattr(demo, "server_app", None) or getattr(demo, "app", None)
    if target_app is not None:
        api_routes = [r for r in fastapi_app.routes if getattr(r, "path", "") != "/"]
        target_app.router.routes[:0] = api_routes
        target_app.openapi_schema = None
        print(f"Injected {len(api_routes)} FastAPI routes onto {type(target_app).__name__}", flush=True)
    else:
        print(f"WARNING: Could not find Gradio FastAPI app; attrs={[a for a in dir(demo) if 'app' in a]}", flush=True)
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
