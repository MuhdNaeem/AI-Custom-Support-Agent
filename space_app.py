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
    # Include all FastAPI routes (/api/*, /health, /docs) on the running Gradio FastAPI app
    if getattr(demo, "app", None) is not None:
        demo.app.include_router(fastapi_app.router)
        demo.app.openapi_schema = None
    demo.block_thread()
