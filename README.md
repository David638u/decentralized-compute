# Decentralizing Compute — Prototype

A working prototype of the stack described in the HackerNoon draft
**"Decentralizing Compute: A Practical Path Out of the GPU Monopoly"**
(draft: https://app.hackernoon.com/articles/6b183811532d292a6e818ec3,
full text saved at `~/workspace/your_files/Decentralize-AI-Hackathon-Draft.md`).

It is the first step from the draft's "What to Do Next" section:
a containerised inference microservice that can be submitted as a job
to a decentralised GPU marketplace, instead of a black-box cloud API.

## The stack (from the draft)

| Piece | Role in this prototype |
| --- | --- |
| **Docker** | Packages the model, environment and inference server in a reproducible image (`Dockerfile`). |
| **Nosana** | Decentralised GPU marketplace. `nosana/job.json` is the job definition submitted to the Nosana scheduler: Docker image, GPU requirement, exposed port, callback URL. |
| **Arweave** | Permanent storage for model checkpoints, dataset shards and run logs, by content-addressable hash. **Not wired up yet** — see "Placeholder weights" below. |
| **Flower** | Federated-training orchestration for short fine-tuning runs across nodes. **Not implemented yet** — listed as the next step, not in this prototype. |
| **FastAPI + PyTorch** | The inference server itself (`app/server.py`), exposed on port 8000. |

## Placeholder weights — read this first

**The model in this prototype is a placeholder, not a real
satellite-image model.** `app/server.py` builds a tiny deterministic
torch `Linear` layer (4 inputs → 3 classes: `urban`, `forest`,
`water`) with a fixed seed (`torch.manual_seed(42)`), so predictions
are reproducible but meaningless as image classification. No large
weights are downloaded, and nothing here is a 92%-accurate satellite
model — the draft's 92% figure was an illustrative example, not a
measured result for this code.

In the full version, real weights would be loaded from Arweave:
publish the checkpoint to Arweave, put its transaction ID in the
`ARWEAVE_WEIGHTS_TX` environment variable (already present in
`nosana/job.json`), and have the server download and verify the hash
on startup instead of building the seeded placeholder.

## How to run it (local, CPU)

```bash
cd ~/workspace/decentralize-compute
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Then:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"features": [0.1, 0.5, -0.2, 0.3]}'
```

## Endpoints

- `GET /health` → `{"status": "ok", "model": "placeholder-linear-v1", "device": "cpu"}`
- `POST /predict` with `{"features": [f1, f2, f3, f4]}` (exactly 4 numbers)
  → `{"prediction": "urban" | "forest" | "water", "class_index": 0-2,
  "probabilities": [p0, p1, p2], "model": "placeholder-linear-v1"}`
  Anything other than 4 features returns HTTP 422.

## Tests

```bash
python -m pytest tests/ -v
```

Uses FastAPI's `TestClient` (no live server needed). Checks `/health`
returns `ok`, `/predict` returns 3 probabilities summing to 1 with the
prediction matching the argmax class, that predictions are
deterministic for the same input, and that a wrong feature count is
rejected with 422.

## Docker

```bash
docker build -t decentralize-compute-prototype .
docker run -p 8000:8000 decentralize-compute-prototype
```

For Nosana (GPU), switch the base image and torch install to the CUDA
variant — see the comment at the top of `Dockerfile`. The CPU image in
this repo is for local testing only.

## Nosana

`nosana/job.json` requests 1 GPU (node needs ≥ 8 GB GPU memory),
2 vCPU, 4 GB RAM, 10 GB disk, exposes port 8000, and runs the
`uvicorn` command. The image URL
`docker.io/Tonoy77/decentralize-compute-prototype:latest` is a
**placeholder** — the image has not been pushed to Docker Hub yet.
`CALLBACK_URL` is also a placeholder (`https://example.com/nosana-callback`).

To deploy for real you need: a GitHub repo (this project is local-only
so far), a pushed Docker image, a Nosana account / wallet with SOL to
pay for the job, and the Nosana CLI (`nosana` / `nosana-node`) to
submit `nosana/job.json`.

## Project layout

```
decentralize-compute/
├── README.md               # this file
├── Dockerfile              # Python 3.11 slim, CPU torch; CUDA note for Nosana
├── requirements.txt        # fastapi, uvicorn, torch (CPU), pydantic, httpx, pytest
├── app/
│   ├── __init__.py
│   └── server.py           # FastAPI server + deterministic placeholder model
├── nosana/
│   └── job.json            # Nosana job definition (validated JSON)
└── tests/
    └── test_server.py      # /health + /predict tests via TestClient
```

## Status

- [x] Local prototype: server, Docker image definition, Nosana job, tests
- [ ] Real model weights from Arweave (`ARWEAVE_WEIGHTS_TX`)
- [ ] Flower federated-training step
- [ ] GitHub repo + pushed Docker image
- [ ] Nosana testnet deployment and cost-per-request benchmark
