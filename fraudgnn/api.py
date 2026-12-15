"""HTTP scoring service.

    python scripts/train.py --out artifacts/sage.pt
    uvicorn fraudgnn.api:app --port 8000

On start-up the service loads the model, warms the streaming state with the
history in data/ (everything before the first test day) and then accepts
transactions in time order.

    POST /score          score one transaction
    GET  /explain/{id}   why a scored transaction got its score
    GET  /health
"""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .explain import explain
from .stream import StreamingScorer


class Transaction(BaseModel):
    src: int = Field(ge=0)
    dst: int = Field(ge=0)
    ts: float = Field(description="seconds since the simulation start")
    amount: float = Field(gt=0)
    channel: Literal["card", "p2p"] = "card"
    new_device: bool = False


class ScoreResponse(BaseModel):
    txn_id: int
    score: float
    flagged: bool
    latency_ms: float


def create_app(scorer: StreamingScorer, keep_last: int = 10_000) -> FastAPI:
    app = FastAPI(title="fraudgnn", version="0.1.0")
    _attach(app, scorer, keep_last)
    return app


def _attach(app: FastAPI, scorer: StreamingScorer, keep_last: int):
    app.state.scorer = scorer
    app.state.recent = OrderedDict()
    app.state.next_id = 0

    @app.get("/health")
    def health():
        s = app.state.scorer
        return {"status": "ok", "model": s.model.encoder_name, "accounts": len(s.open_ts),
                "last_ts": s.hist["ts"][-1] if s.hist["ts"] else None,
                "refresh_every_sec": s.refresh_every, "threshold": s.threshold}

    @app.post("/score", response_model=ScoreResponse)
    def score(t: Transaction):
        s = app.state.scorer
        if s.hist["ts"] and t.ts < s.hist["ts"][-1]:
            raise HTTPException(409, "transactions must arrive in time order")
        channel = 1 if t.channel == "p2p" else 0
        # unseen accounts are registered as opened right now
        s.register_account(t.src, False, t.ts)
        s.register_account(t.dst, channel == 0, t.ts)
        r = s.score(t.src, t.dst, t.ts, t.amount, channel, int(t.new_device))
        txn_id = app.state.next_id
        app.state.next_id += 1
        app.state.recent[txn_id] = (t.src, t.dst, s.edge_scaler(s.features_last[None])[0])
        if len(app.state.recent) > keep_last:
            app.state.recent.popitem(last=False)
        return ScoreResponse(txn_id=txn_id, score=round(r.score, 6),
                             flagged=r.score >= s.threshold, latency_ms=round(r.latency_ms, 3))

    @app.get("/explain/{txn_id}")
    def why(txn_id: int):
        if txn_id not in app.state.recent:
            raise HTTPException(404, "unknown or expired txn_id")
        src, dst, e = app.state.recent[txn_id]
        s = app.state.scorer
        x, ei = s._graph
        return explain(s.model, x, ei, src, dst, torch.from_numpy(e))


@asynccontextmanager
async def _lifespan(app: FastAPI):
    from . import artifacts
    from .data import Split, load_or_simulate
    from .features import DAY

    art = artifacts.load(os.environ.get("FRAUDGNN_MODEL", "artifacts/sage.pt"))
    accounts, txns = load_or_simulate(os.environ.get("FRAUDGNN_DATA", "data"))
    start = Split().test_start * DAY
    scorer = StreamingScorer(art["model"], accounts["open_ts"].to_numpy(),
                             (accounts["kind"] == "merchant").to_numpy(), art["node_scaler"],
                             art["edge_scaler"], art["window"],
                             float(os.environ.get("FRAUDGNN_REFRESH_SEC", 3600)), art["threshold"])
    scorer.warm_up(txns[txns.ts < start])
    _attach(app, scorer, 10_000)
    yield


app = FastAPI(title="fraudgnn", version="0.1.0", lifespan=_lifespan)
