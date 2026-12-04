# Architecture

Adapted from SolarWM's architecture notes; SparkStreamer keeps the same package
layout under `sparkstreamer/`.

SparkStreamer is organized around four independent contracts: configuration,
data, model backends, and execution. A model family owns model-specific math;
it does not own dataset semantics, process topology, checkpoint policy, or
command-line entrypoints.

```text
sparkstreamer CLI (python -m sparkstreamer)
  -> strict versioned run config (schema sparkstreamer.run.v1)
  -> deterministic data plan -> local or object-store (GCS) transport
  -> model backend registry   -> MiniMax-H3 (minimax_h3)
  -> train, infer, or preencode engine
  -> manifest + checkpoint + validation outputs
```

## Package boundaries

- `sparkstreamer.config`: loading, path resolution, strict
  validation, and stable resolved-config output.
- `sparkstreamer.data`: canonical indexes, virtual occurrences,
  rank/worker/SP ownership, frame starts, camera conventions, and
  transport-independent sample materialization.
- `sparkstreamer.backends`: lazily imported model-family plugins.
  A backend declares its supported stages and validates its backend-specific
  configuration. The registry contains one builtin, `minimax_h3`.
- `sparkstreamer.training`: stage/objective orchestration,
  distributed topology, EMA, checkpoint transactions, and finite-value policy.
- `sparkstreamer.inference`: the same backend and camera path used
  by validation.
- `sparkstreamer.preencode`: versioned raw-to-latent production and
  schema checks.
- `sparkstreamer.checkpoint` and `sparkstreamer.runtime`:
  checkpoint storage, provenance, output layout, and distributed helpers.
- `sparkstreamer.serving`: the vLLM-Omni plugin used for
  deployment (see [Deployment](deployment.md)).

## Dependency direction

Core modules never import a concrete backbone. Backends may import core
protocols, but backend-to-backend imports are prohibited. Dataset readers do
not infer camera normalization from a class or dataset name. Local and bucket
access are transports beneath one canonical index and sampler.

## Component contracts

Each component has a documented input/output contract, deterministic fixtures
(under `tests/`), and a run manifest that binds the resolved
configuration and input identities.
