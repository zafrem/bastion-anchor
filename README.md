# Bastion-Anchor (Module E)

## Overview
**Bastion-Anchor** protects the embedding layer and ensures output integrity in the RAG pipeline. It adds noise to embeddings to make privacy attacks harder, measures bias, and checks that LLM responses stay grounded.

## Symmetric Security Modes
Anchor applies security at both ends of the embedding lifecycle:

### Phase 1: Input Security (Anchor-IN)
When documents are being indexed or queries are being searched:
- **Noise Injection:** Gaussian or Laplacian noise is added to embeddings.
- **Privacy Protection:** Aims to make reconstructing text from vectors harder. This is not formal differential privacy, and resistance to an inversion attack has not been measured. At the default σ = 0.01, a 1024-dimension unit vector keeps a cosine similarity of about 0.95 with the original.
- **Bias Measurement:** Uses WEAT (Word Embedding Association Test) to detect model bias.

### Phase 2: Output Security (Anchor-OUT)
When the LLM generates a response:
- **Response Verification:** Analyzes response text for bias and stereotypes.
- **Semantic Drift:** Detects if the response has drifted from the query or source context.
- **Grounding & Quality:** Verifies the response is grounded in the retrieved documents.

## Key Features
- **Configurable Noise Injection:** Supports Gaussian and Laplacian strategies with per-tenant overrides.
- **Norm Preservation:** Maintains vector unit length for compatibility with cosine similarity.
- **Bidirectional Bias Analysis:** Measures bias in both input embeddings and output response text.
- **Quality Monitoring:** Tracks recall@K preservation and end-to-end response quality.

## Documentation
- [Design Document](DESIGN.md)
- [SRS Document](docs/13_module_anchor_srs_v3.md)
- [Technical Guide](docs/TECHNICAL_GUIDE.md)

**Technical deep-dives (code-based):**
- [Embedding Noise Injection](docs/embedding-noise-injection.md)
- [Embedding Model Bias Verification](docs/embedding-bias-verification.md)

## Getting Started

Anchor is a **Python / FastAPI** service.

### Prerequisites
- Python 3.11+
- (Optional) NATS for event streaming — Anchor runs without it and keeps trying to connect

### Install
```bash
make install          # = pip install -e .
```
Using a virtual environment is recommended (`python -m venv .venv && . .venv/bin/activate`).

### Run
```bash
export ANCHOR_AUTH_TOKEN=$(openssl rand -hex 32)
make run              # = python -m anchor.main --config config/config.yaml
```
Anchor starts the REST API on **:8083** and gRPC on **:9093**.

**Caller authentication.** Anchor governs per-tenant noise levels and runtime configuration, so it refuses to start without `server.auth_token` (or the `ANCHOR_AUTH_TOKEN` environment variable) unless `server.allow_unauthenticated: true` is set (development only). With a token configured, all REST and gRPC calls except `/v1/health*`, `/v1/metrics`, and the gRPC `Health` RPC require `Authorization: Bearer <token>`.

**gRPC TLS.** The gRPC port is plaintext by default. Set `server.grpc_tls_cert` and `server.grpc_tls_key` (PEM files) to serve it over TLS, and `server.grpc_tls_client_ca` to require client certificates (mutual TLS). The files are re-read when they change, so rotation needs no restart; a half-set or unusable configuration makes Anchor refuse to start. `scripts/gen-dev-certs.sh` (repository root) creates development certificates.

### Development
- `make test`   — pytest suite
- `make lint`   — ruff check
- `make format` — ruff format

## API Interfaces
- **REST API:** `:8083` — `/v1/anchor/secure`, `/v1/anchor/verify`, `/v1/anchor/bias`, `/v1/anchor/quality`, `/v1/anchor/drift`
- **gRPC:** `:9093`
- **Health:** `GET /v1/health`
- **Metrics:** Prometheus at `GET /v1/metrics`

## Events

Anchor publishes its events to NATS at `events.nats_url`, where Tracker reads them. The shipped config points at `nats://nats:4222`, the Docker host name. If NATS is not reachable it keeps retrying, and requests are not affected. Set the URL to `""` to publish nothing; the `events.enabled` key is accepted but not read.

## Integration
Anchor follows the Bastion-RAG standard gRPC and REST patterns, typically sitting between Module C (Navigator) and the LLM, and feeding metrics to Module D (Tracker).

---

References: [Embedding Noise Injection](https://codeforlife.dev/bastion-rag-4-anchor-embedding-noise-injection/) ([KO](https://codeforlife.dev/bastion-rag-4-anchor-%ec%9e%84%eb%b2%a0%eb%94%a9-%eb%85%b8%ec%9d%b4%ec%a6%88-%ec%a3%bc%ec%9e%85/)) · [Bias Verification](https://codeforlife.dev/bastion-rag-embedding-model-bias-verification/) ([KO](https://codeforlife.dev/bastion-rag-4-anchor-%ec%9e%84%eb%b2%a0%eb%94%a9-%eb%aa%a8%eb%8d%b8-%ed%8e%b8%ed%96%a5%ec%84%b1-%ea%b2%80%ec%a6%9d/)) · [Bastion-RAG](https://codeforlife.dev/bastion-project-security-rag/) · [codeforlife.dev](https://codeforlife.dev/)
