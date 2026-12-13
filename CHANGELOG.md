# Relay development log

## 2026-12-13 • First public snapshot

These milestones reconstruct the experiments leading to the first public commit.

1. Compared exo, llama.cpp and Garlic LLM. Chose a contiguous split to keep each device’s layer state local.
2. Tested a small CPU fixture and ported the Garlic Q4i GPU path to accept intermediate activations. Built the Mac coordinator and a separate OpenOrbis console application.
3. Added connection checks and recovery after a failed connection and a console restart crash. Preserved the full PS4 reference so the split test could resume independently.
4. Checked the sparse full and split outputs on hardware. Added warm benchmarking, upload progress and separate Mac and round-trip timings.
5. Converted pretrained Qwen3.5-4B, added chat, local reference inference and a local API. Verified the Canberra response and a second warm chat on the console.
6. Built a separate experimental cache package. Added optional Metal projections and memory-based placement. Hardware validation remains open for these features.
7. Added Huihui 4B as a separate checkpoint, optimized Mac Q4i projections with NEON and measured the Mac-only improvement. Verified all 31 prefix boundaries on the Mac.

See [the experiment log](docs/Experiments.md) for measurements and limitations.

## 2026-12-13 • Project updates

Added six [short posts for X](docs/X) covering the launch, hardware tests, speed improvements and the next experiment.

## 2026-12-13 • Longer replies

Removed the 128-token chat default, added live Terminal output and exposed the available reply budget. The split API now distinguishes a natural stop from hitting the limit.

## 2026-12-13 • Sampling and repetition controls

Added seeded temperature, top-K and top-P sampling, repetition and frequency penalties, a phrase filter and a loop stop. Added the separate Relay GPU Sample worker with a compact candidate protocol. Original workers retain greedy decoding by default. Explicit full-score mode enables sampling on those workers at a high network cost. Comparison runs remain greedy.

## 2026-12-13 • Multiline input

Recorded the first physical sampling run. Added bracketed paste and explicit /paste, /send and /cancel commands to the Terminal client.
