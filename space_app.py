"""Hugging Face Spaces entrypoint serving the FastAPI backend on port 7860."""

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

app = fastapi_app

# Optional tiny Gradio status page at /status if Gradio is compatible
try:
    import gradio as gr

    with gr.Blocks(title="AI Customer Support Agent API") as info_ui:
        gr.Markdown(
            "# AI Customer Support Agent — Backend API\n"
            "This free Hugging Face Space hosts the **FastAPI + LangGraph + ChromaDB** backend.\n\n"
            "- Health check: `/health`\n"
            "- OpenAPI docs: `/docs`\n"
            "- Live React 19 UI: https://ai-support-agent-ui.vercel.app\n"
        )

    app = gr.mount_gradio_app(fastapi_app, info_ui, path="/status")
    demo = info_ui
except Exception as exc:
    print(f"Gradio mount skipped (serving pure FastAPI): {exc}", flush=True)

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    print(f"Starting FastAPI backend on 0.0.0.0:{port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port)
