# Attribution & Clean-Room Reference Credits

## Clean-Room Engineering Statement

All runtime source code inside `studio/` is **authored completely from scratch** using high-level mathematical and architectural principles (factorized conditional VAEs, flow-matching/diffusion ODEs, cross-attention identity conditioning, and differentiable DSP synthesis). **Zero source code is copied verbatim** from any external repository, and external reference repositories are never imported at runtime or redistributed inside `studio/`. Automated AST normalization and 5-gram shingle verification (`studio/data/check_code_originality.py`) enforce this separation continuously.

---

## Verified Permissive GitHub Reference Repositories (`architecture_study_only`)

Every repository below was live-verified for permissive licensing and commit provenance before any architectural study. Note: `cloneofsimo/minDiffusion` was **explicitly excluded** during our M1 legal audit because its repository root lacked a `LICENSE` file and `README.md` license statement (`NOASSERTION`), and was replaced by `TeaPearce/Conditional_Diffusion_MNIST` (`MIT`).

| # | Repository | Canonical URL | Verified License (SPDX) | License Evidence | Verified Commit SHA | Architectural Concept Studied |
|---|---|---|---|---|---|---|
| 1 | `unnir/cVAE` | `https://github.com/unnir/cVAE` | `MIT` | `README.md` (`## License` declares `MIT`; no separate `LICENSE` file) | `8451c61770b3fd47bd9b166b1061f00606c25d39` | Conditional VAE conditioning layout & KL-divergence objective |
| 2 | `julian-8897/conv-vae-pytorch` | `https://github.com/julian-8897/conv-vae-pytorch` | `MIT` | `LICENSE` (`MIT`) | `78ed3421402c517bc145c6b1b623c2f840f76479` | Convolutional encoder/decoder spatial downsampling & latent projection |
| 3 | `pytorch/examples` | `https://github.com/pytorch/examples` | `BSD-3-Clause` | `LICENSE` (`BSD-3-Clause`, `vae/` subpath) | `acc295dc7b90714f1bf47f06004fc19a7fe235c4` | Minimal PyTorch VAE training loop & reconstruction/KL loss structure |
| 4 | `TeaPearce/Conditional_Diffusion_MNIST` | `https://github.com/TeaPearce/Conditional_Diffusion_MNIST` | `MIT` | `LICENSE` (`MIT`) | `657b49854bbf844caa5580177243ae607c79339f` | Classifier-free guidance & context injection in compact U-Net blocks |
| 5 | `lucidrains/denoising-diffusion-pytorch` | `https://github.com/lucidrains/denoising-diffusion-pytorch` | `MIT` | `LICENSE` (`MIT`) | `c8155b1dc622e3f1ef0d53dc6e5a570ca105bcec` | Sinusoidal timestep embeddings, residual blocks & noise scheduling |
| 6 | `bharqav/tiny-diffusion` | `https://github.com/bharqav/tiny-diffusion` | `MIT` | `LICENSE` (`MIT`) | `91af42d0ec9f31cd2c5715a9ca2f5db1c75d2a6b` | Lightweight CPU-friendly denoising step formulation |
| 7 | `karpathy/nanoGPT` | `https://github.com/karpathy/nanoGPT` | `MIT` | `LICENSE` (`MIT`) | `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` | Clean causal transformer block, LayerNorm, weight tying & deterministic training |
| 8 | `magenta/ddsp` | `https://github.com/magenta/ddsp` | `Apache-2.0` | `LICENSE` (`Apache-2.0`) | `676aa9d8016e9b0e962d02cb9133081439e4a435` | Harmonic-plus-noise neural audio synthesis principles |

---

## Verified Permissive Seed Dataset Sources

All training/evaluation seed assets stored in `data/verified_raw/` are real public items retrieved over HTTPS with HTTP receipts (`sources/ingest_receipt.json`) and SHA-256 verification (`sources/manifest.json`):

| Source / Platform | Items Included | Verified Licenses (SPDX) | Notes |
|---|---|---|---|
| **Wikimedia Commons** (`upload.wikimedia.org`) | Character portraits, near/far scenery JPEGs, CC0/CC-BY-SA-4.0 audio WAVs | `CC0-1.0`, `CC-BY-SA-4.0` | Per-item `extmetadata` checked; attribution preserved for `CC-BY-SA-4.0` |
| **Freesound via Openverse** (`cdn.freesound.org` / `api.openverse.org`) | Synth & ambient CC0 MP3 stems | `CC0-1.0` | Filtered strictly to `CC0-1.0` / `PDM-1.0` / `CC-BY-3.0+` |
| **Fashion-MNIST** (`github.com/zalandoresearch/fashion-mnist`) | `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz` | `MIT` | Zalando Research MIT-licensed 28x28 benchmark subset |
