"""
Server entry point for OpenEnv multi-mode deployment.
Imports and re-exports the FastAPI app from the root app module.
"""
import sys
import os

# Ensure root directory is on path so root app.py is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app  # noqa: F401


def start():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)
