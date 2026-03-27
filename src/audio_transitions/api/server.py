"""FastAPI server for transition recommendations."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from audio_transitions.config import cfg

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Audio Transition Recommender",
    description="Recommends songs that create high-quality audio transitions.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global retriever — initialized on startup
_retriever = None
_catalog = None


class TransitionRequest(BaseModel):
    track_id: str
    k: int = 10


class TransitionResult(BaseModel):
    track_id: str
    score: float
    rank: int
    bpm: float
    key_name: str


class TransitionResponse(BaseModel):
    query_track_id: str
    results: list[TransitionResult]


@app.on_event("startup")
async def startup():
    """Load model and index on startup."""
    global _retriever, _catalog
    import pandas as pd
    from audio_transitions.retrieval.retriever import build_retriever

    try:
        _retriever = build_retriever()
        _catalog = pd.read_csv(cfg.paths.metadata_dir / "full_catalog.csv")
        logger.info("Retriever loaded successfully")
    except Exception as e:
        logger.warning(f"Failed to load retriever on startup: {e}")
        logger.warning("Server running without retriever. Train a model first.")


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": _retriever is not None,
    }


@app.post("/transitions", response_model=TransitionResponse)
async def get_transitions(request: TransitionRequest):
    """Get transition recommendations for a track by ID."""
    if _retriever is None:
        raise HTTPException(503, "Model not loaded. Train a model first.")

    track_data = _catalog[_catalog["track_id"] == request.track_id]
    if len(track_data) == 0:
        raise HTTPException(404, f"Track '{request.track_id}' not found in catalog")

    track_data = track_data.iloc[0]

    try:
        query_emb = np.load(track_data["end_emb_path"]).astype(np.float32)
    except Exception as e:
        raise HTTPException(500, f"Failed to load embedding: {e}")

    query_meta = {
        "bpm": float(track_data.get("end_bpm", 0)),
        "rms_energy": float(track_data.get("end_rms", 0)),
        "key_idx": int(track_data.get("end_key_idx", 0)),
    }

    results = _retriever.retrieve(
        query_emb, query_meta, k=request.k,
        exclude_track_id=request.track_id,
    )

    return TransitionResponse(
        query_track_id=request.track_id,
        results=[TransitionResult(**r) for r in results],
    )


@app.get("/tracks")
async def list_tracks(limit: int = 50, offset: int = 0):
    """List available tracks in the catalog."""
    if _catalog is None:
        raise HTTPException(503, "Catalog not loaded")

    tracks = _catalog.iloc[offset:offset + limit]
    return {
        "total": len(_catalog),
        "offset": offset,
        "tracks": [
            {
                "track_id": row["track_id"],
                "bpm": float(row.get("end_bpm", 0)),
                "key_name": row.get("end_key_name", ""),
            }
            for _, row in tracks.iterrows()
        ],
    }
