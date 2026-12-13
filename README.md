# Relay — one language model across a Mac and a PS4

An experimental runtime for Apple Silicon and PlayStation 4 homebrew. In the tested configuration the Mac runs the first three layers of Qwen3.5-4B. The console GPU runs the remaining 29. Both devices contribute to every generated token.

**Hardware result** · The split model answered “Canberra” just as the Mac-only reference did. A warm chat reply ran at 5.74 tokens/s. The optimized Mac alone is faster on this model. Running a model larger than Mac memory remains an open goal.

[Experiments](docs/Experiments.md) · [Development log](CHANGELOG.md) · [LinkedIn draft](docs/LinkedIn.md) · [X drafts](docs/X) · [License](LICENSE)

## Build and run

Use the command line developer tools and Python 3 on Apple Silicon. Start in the repository root.

    ./Build-Mac.command
    ./Get-Qwen.command
    ./Chat.command mac

For the console build, configure OpenOrbis or start Docker Desktop. Substitute your own private IPv4 addresses throughout this guide. The examples use 192.168.1.10 for the Mac and 192.168.1.20 for the PS4. Use the original package first on a console already configured for homebrew.

    ./Make-GPU-Package.command 192.168.1.10

Install the locally built package, open Relay GPU, then run the following on the Mac.

    ./Check-PS4.command 192.168.1.20
    ./Check-Chat.command 192.168.1.20
    ./Chat.command 192.168.1.20

Keep the worker on a trusted private LAN. Model weights, paired installers and local configuration are excluded from this repository.

## Sampling and repetition

Mac-only chat samples by default. For compact distributed sampling, build the separate Relay GPU Sample 1.07 package with ./Build-PS4-Sample.command 192.168.1.10 using your Mac LAN address. Install it next to the original worker, close other Relay workers and launch Sample. It uses the same port, supports fast prefill and stores its own shard in /data/relay-rlay00004.bin. Allow up to 4.74 GB during replacement. The new Mac client detects this edition automatically. Expect a cold upload on the first use. The CLI should say “sampling · 64 candidates”. Verify on your console before relying on this experimental worker.

    ./Chat-Huihui.command mac
    ./Chat-Huihui.command 192.168.1.20
    RELAY_TEMP=0.8 RELAY_TOP_P=0.9 RELAY_TOP_K=40 RELAY_REPEAT=1.12 RELAY_FREQ=0.15 ./Chat-Huihui.command mac

Those are the defaults. Set RELAY_SEED to an unsigned integer for repeatable draws on the same backend. Set RELAY_TEMP=0 for greedy selection. Allowed ranges are 0–2 for temperature and frequency, 1–64 for K, 0.001–1 for P and 1–2 for repetition. Penalties apply to the last 256 generated tokens within the raw top 64. The sampler avoids completing a repeated 12-token phrase within 512 tokens when alternatives exist. A separate guard stops three identical adjacent blocks of 12–96 tokens, including in greedy chat. This may interrupt intentional repetition such as code or lists. It cannot detect all paraphrases or guarantee diverse writing.

Older PS4 workers use greedy selection with loop detection. For sampling on an existing worker without reinstalling, use RELAY_FULL_SCORES=1 ./Chat-Huihui.command 192.168.1.20. This transfers 993,280 bytes per processed position, including the prompt, and may be much slower. The new package instead returns 512 bytes per generated token. Check-Chat.command uses greedy selection for comparison.

## Multiline chat

For reliable multiline input enter /paste on its own line, paste the message, then enter /send on a new line. Use /cancel to discard the block or /clear to reset the conversation. Terminals supporting bracketed paste also group pasted lines automatically when waiting at the prompt. Press Return after pasting. Use /paste on terminals that do not support it.

The sampling worker has now run on physical hardware. One warm 1,050-token reply reached 7.90 tokens/s. See the experiment log for timing caveats.

## Reply length

The native Qwen and Huihui chats use all remaining context by default. The window holds 8,192 processed positions including the template, history and prompt. The final prompt position predicts the first output token. Generation stops naturally or at the remaining limit. Interactive Terminal sessions print text as it arrives. Use /clear to reset history. Relaunch after rebuilding to pick up the change. Restarting chat discards the current conversation.

Use RELAY_TOKENS=512 for a shorter CLI limit or max_tokens in the local split API. Check-Chat.command intentionally requests 16 tokens. The API remains nonstreaming.

## Huihui edition

Use the Checkpoint menu in the new Mac app to select Standard Qwen3.5-4B or Huihui 4B · Abliterated. The original model stays available. For the CLI, build with ./Build-Mac.command after extracting source. Run these from the Relay directory.

    ./Chat-Huihui.command mac
    ./Chat-Huihui.command 192.168.1.20

The first invocation downloads and converts [Huihui](https://huggingface.co/huihui-ai/Huihui-Qwen3.5-4B-abliterated/tree/5581467dfd52bf338c782006a6cdce05c42594be) if needed. Allow about 8.41 GB of traffic and 2.37 GB of storage plus working space. The weights are separate from the app. Rerun the same command after an interruption. Use only one downloader at a time. To check split answers after CLI setup run

    RELAY_MODEL="$PWD/models/huihui/qwen3.5-4b-q4i.bin" ./Check-Chat.command 192.168.1.20

Close and reopen the original Relay GPU once before switching weights. Keep it running after upload. This edition needs no PS4 software change. The first upload at cut 3 is about 2.18 GB. The PS4 must be paired with the Mac's current LAN address. Keep the cache edition toggle off for the original console worker.

The Apple Silicon CPU path now unpacks Q4i nibbles with NEON and accumulates in FP32. Leave experimental Metal off to reproduce the CPU results. Run ./Speed.command to compare the original scalar and NEON kernels on three Mac layers. The test uses 4 warmup and 64 measured positions, rejects nonfinite results and requires relative RMS error under 0.001. Different reduction orders can change greedy choices on near ties.

On the standard Qwen model, three runs per version produced identical 32-token continuations for “Count from one to fifty using words.” Median Mac-only throughput went from 4.99 to 12.06 tokens/s. First-three-layer median time fell from 13.365 to 5.55 ms per position. See release-tests/decode.txt and speed.txt. These are Mac CPU tests. The console and network dominate the original split timings. No new hardware split benchmark is included.

This checkpoint is Qwen3.5 dense 4B. Relay cannot load Qwen4 MoE Basalt, Ollama GGUF or the 9B model via its PS4 path. The Ollama selector runs separately on the Mac.

# Relay • Qwen3.5-4B on Apple Silicon and PS4

Relay runs a single text model. The Mac tokenizes, embeds, evaluates the first N layers and sends a 2,560-element FP32 residual to the PS4 for each position. The console runs the remaining layers and output projection, retaining their recurrent and attention history during the request. The Mac samples from candidates when available. Legacy workers normally select a single token. Each chat turn replays history. Weight reuse survives turns while the worker stays open.

## Quick start

Use an Apple Silicon Mac with the command line developer tools, Python 3 and curl. From this source folder run the following commands once if starting from scratch.

    ./Build-Mac.command
    ./Get-Qwen.command
    ./Launch-Mac.command

The app also offers model setup. The CLI defaults to models/qwen3.5-4b-q4i.bin and falls back to ~/Library/Application Support/Relay/models. Set RELAY_MODEL to override the CLI path. The app bundle is ad hoc signed. The model is separate from both installers. The converter fetches about 8.4 GB from [Qwen](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a), checks ranges and tensor coverage, and writes a 2,369,046,528-byte Garlic Q4i file. Rerun to resume an interrupted conversion. Use only this architecture and layout. GGUF files cannot be substituted.

    ./Chat.command mac
    ./Check-Chat.command 192.168.1.20
    ./Chat.command 192.168.1.20

The first command works offline after setup. Enter /quit to exit or /clear to reset history. Before the comparison, close and reopen the original Relay GPU once if it still has synthetic weights loaded. Wait for Waiting for Mac. Keep it open between comparison and chat. The comparison logs both outputs in build/chat-* and checks nonempty exact text equality. Inspect both answers even if they agree. Floating-point reductions may differ between devices.

## LAN and PS4

Use a trusted private LAN, preferably Ethernet. Both packages listen on TCP 9431 and allow the paired Mac IPv4 address 192.168.1.10. IP filtering does not provide encryption or cryptographic authentication. No port forwarding. Run only one worker at a time. Check the addresses with ./Check-PS4.command. For a changed Mac address rebuild with the new address using the OpenOrbis setup in Native-PS4.command or the Docker build.

* Original RLAY00002 uses the default three Mac layers. Leave fast mode off. Relaunch before changing weights or split.
* Optional RLAY00003 is built with ./Build-PS4-Cache.command 192.168.1.10. It stores one verified shard in /data/relay-rlay00003.bin. Allow space for the old and temporary replacement files, up to 4.74 GB total. Cache contains weights only. The package passed structural checks. Console startup, disk permissions, restart stability, fast prefill and cache reuse need hardware verification.
* For RLAY00003 first check normal mode, then try RELAY_FAST=1 ./Check-Chat.command 192.168.1.20 to skip unnecessary prompt projections. Relaunch before trying RELAY_CUT=8 RELAY_FAST=1 ./Chat.command 192.168.1.20. Larger cuts move work to the Mac and require a new upload. Cuts 1–31 are experimental. Automatic placement estimates memory and cannot predict speed.
* Optional RELAY_METAL=1 ./Chat.command mac enables experimental Mac Q4i projections with CPU fallback. Verify the backend in the printed timings.

For split integration enable GPU chat API in Relay. Use http://127.0.0.1:9433/v1 with model relay-qwen35-4b. The endpoint accepts one nonstreaming text request at a time. Local programs can submit requests without a key.

## Evidence and limits

The original PS4 passed the sparse synthetic full-versus-split test on hardware with zero peak difference across 1,986,560 logits. The warm synthetic median was 5.71 tokens/s with 639.2 ms to first token. The 150.52 ms round trip includes both console work and networking. A cold 2.18 GB upload took 380.1 seconds separately. These numbers cannot predict pretrained performance. A previous console relaunch crashed with CE-34878-0. The cause remains unknown.

At cut 3 the Mac evaluates 548,533,248 weight bytes plus 6,586,368 bytes of recurrent state. The PS4 receives 2,178,094,080 bytes including the shared embedding used as the output head. The console reported 2,441,161,472 GPU bytes used in a 2,483,027,968-byte arena. The Mac still needs the full file on disk and briefly reads the remote weights for hashing and upload. These counts exclude OS and process overhead. Context is bounded at 8,192 processed positions. This model fits the Mac alone. No capacity gain beyond Mac memory has been demonstrated.

See release-tests for logs. Run python3 garlic/test_cuts.py models/qwen3.5-4b-q4i.bin to compare all CPU prefixes with the full CPU path at three positions. The test requires exact residual equality. Run python3 garlic/test_quant.py for quantization checks. The original Verify-GPU.command and Benchmark-GPU.command load synthetic weights and require a separate console session. They do not generate language.

Garlic at ce3c1497d35db882dae2e86b4fca6fbddc6b2482 is the source of garlic/upstream.c (chat/engine.c), engine.h, tokenizer.c/h, tokenizer.bin, original.idx (assets_4b/model.idx), kernels.bin and shaders. See LICENSE and the upstream project for credits. The port generator verifies original engine, index and kernel hashes and writes engine.c and assets.h. It retains the real GPU command encoder, PMQ5 tensor layout, Q4i kernels, cache routines and GPU startup self-test. It removes speech, speculative decoding and batched prefill. The full reference uses the same single-position kernels as the split. The production build uses the original compiled GPU kernels. The Mac C code implements their recurrent math with different floating-point reduction order.
## Feasibility at pinned revisions

* [exo a60b956](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/engines/mlx/auto_parallel.py) implements pipeline placement with PipelineShardMetadata and MLX first/last layer adapters. A PS4 worker would need an execution backend and transport compatible with that pipeline.
* [Garlic ce3c149, engine.c](https://github.com/leonardo-alegria/garlic-llm/blob/ce3c1497d35db882dae2e86b4fca6fbddc6b2482/chat/engine.c) loads PMDL/PMQ5 model.idx in load_index (line 278). engine_init (351) reserves the GPU arena, installs kernels, allocates caches and reads model data. Embeddings can also be fetched as rows via fetch_row. step (809) first fills e->x from the token embedding, then loops from zero through n_layers, using global layer_base and full_mask, and finishes with the output stage. prefill has a separate batched implementation. engine_run takes tokens and a position. engine_state_copy (1168) handles convolution and delta-rule state for recurrent layers. Full-attention layers maintain key/value buffers indexed by position.
* [Garlic API](https://github.com/leonardo-alegria/garlic-llm/blob/ce3c1497d35db882dae2e86b4fca6fbddc6b2482/chat/api.c) parses HTTP and queues chat jobs in serve_chat. Its chat interface has no residual tensor input or layer-range selector.
* [llama.cpp 2efe7f1, Qwen3.5](https://github.com/ggml-org/llama.cpp/blob/2efe7f1d41f5c7403387e4e8fe1fa02a81e126ba/src/models/qwen35.cpp) builds both attention and recurrent layers. Its [RPC backend](https://github.com/ggml-org/llama.cpp/blob/2efe7f1d41f5c7403387e4e8fe1fa02a81e126ba/tools/rpc/README.md) requires a matching ggml worker. Garlic exposes neither that protocol nor a ggml backend.


## Release checks

The converted file SHA-256 on this Mac was cbcc50caae9af1ac02cc6f4b3fbd797b8e08f0ae6407a3ba7bb16ab70cbd41a8. All 31 CPU cuts matched at three positions with these weights. The capital, arithmetic and Sydney checks overlapped in time. Use solo.txt for the isolated CPU sample. See the experiment log for pretrained console observations.

For native PS4 builds set OO_PS4_TOOLCHAIN, PS4_CLANG and PS4_LLD if the local defaults differ. The toolchain must include the macOS create-fself and PkgTool.Core executables. Keep the existing console app for the first test.
