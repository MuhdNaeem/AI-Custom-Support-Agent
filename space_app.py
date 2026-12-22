"""Hugging Face Spaces entrypoint serving the FastAPI backend + ZeroGPU-compatible status UI."""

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

from app.main import app as fastapi_app

try:
    import spaces

    @spaces.GPU
    def _gpu_ping() -> str:
        return "Backend ready"
except Exception:
    def _gpu_ping() -> str:
        return "Backend ready"

import gradio as gr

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

# Keep all FastAPI routes (/api/*, /health, /docs) directly at root
app = gr.mount_gradio_app(fastapi_app, demo, path="/status")

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")), app=app) if False else None
