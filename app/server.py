"""Placeholder inference server for the Decentralize AI Hackathon prototype.

This is a *prototype*, not a production model:

- The model is a tiny deterministic torch Linear layer (4 inputs -> 3
  classes) with a fixed seed. It is a stand-in for a real classifier so
  the Docker / Nosana / API plumbing can be tested end to end.
- It does NOT classify real satellite images and must not be described
  as a 92%-accurate satellite model. The draft's 92% figure was an
  illustrative example, not a measured result for this code.
- In the full version, real weights would be loaded from Arweave
  (see README.md) instead of the random-but-seeded weights below.
"""

import torch
import torch.nn as nn
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_NAME = "placeholder-linear-v1"
CLASSES = ["urban", "forest", "water"]
N_FEATURES = 4

# Fixed seed => the same weights (and therefore the same predictions)
# on every run, on every machine. That is what makes the tests
# deterministic and the run reproducible from the recorded weights.
torch.manual_seed(42)


class PlaceholderModel(nn.Module):
    """4-feature input -> 3-class logits. Placeholder only."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(N_FEATURES, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


model = PlaceholderModel()
model.eval()

app = FastAPI(
    title="Decentralized Compute — Prototype Inference Server",
    description=(
        "Placeholder inference service for the Decentralize AI Hackathon. "
        "Runs a tiny deterministic torch model; real weights would be "
        "loaded from Arweave in the full version."
    ),
    version="0.1.0",
)


class PredictRequest(BaseModel):
    """Four numeric features, e.g. summarised image statistics.

    In the full version these would be features extracted from a
    satellite image; here they are just the placeholder model's input.
    """

    features: list[float] = Field(
        ..., min_length=N_FEATURES, max_length=N_FEATURES,
        description=f"Exactly {N_FEATURES} numeric features.",
    )


class PredictResponse(BaseModel):
    prediction: str
    class_index: int
    probabilities: list[float]
    model: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_NAME, "device": "cpu"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    with torch.no_grad():
        x = torch.tensor([req.features], dtype=torch.float32)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].tolist()
    idx = max(range(len(probs)), key=lambda i: probs[i])
    return PredictResponse(
        prediction=CLASSES[idx],
        class_index=idx,
        probabilities=probs,
        model=MODEL_NAME,
    )
