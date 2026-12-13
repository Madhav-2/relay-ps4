# What ran on hardware

Tested on an Apple Silicon MacBook Air and a PS4 running firmware 9.00 with GoldHEN. The console was already configured for homebrew. No firmware changes were part of the experiment.

## One decoding step

1. The Mac applies the chat template, tokenizes and embeds the input. At the tested split it runs layers 0–2.
2. The Mac sends a 2,560-element FP32 residual (10,240 bytes plus framing) over a private LAN.
3. The PS4 runs layers 3–31 and the output head. Each side owns the history for its layers. In normal chat the console returns the winning token ID. Trace mode returns full scores for comparison.
4. The Mac decodes the result and repeats. A new turn replays the conversation. Reusing weights avoids a cold transfer but does not preserve the conversation cache across requests.

## Results and evidence

| Trial | Observation | Scope |
| --- | --- | --- |
| Sparse Q4i reference vs split | 8 × 248,320 logits, peak absolute difference 0 | Physical PS4, deterministic synthetic weights |
| [Warm synthetic benchmark](../release-tests/speed-20261213-143115.txt) | 5.71 tokens/s, 639.2 ms to first token | Median of three runs with 4 prompt IDs and 64 decode steps |
| Cold synthetic upload | 2.18 GB in 380.1 s | Separate run, excluded from generation timing |
| Pretrained capital question | Both answers were Canberra. Split took 4.53 s to first token | Mac-only vs physical split, text comparison only |
| Pretrained greeting | 5.74 tokens/s, 2.54 s to first token, 225,408 bytes up and 140 down | One warm split reply |
| [Standard 4B CPU](../release-tests/decode.txt) | Median 4.99 → 12.06 tokens/s | Three runs per implementation, same 32-token continuation |
| [Huihui 4B CPU](../release-tests/hui-speed.txt) | Median 16.36 tokens/s | Three separate Mac-only runs |

The console chat and cold upload observations come from terminal output. The linked logs are individual tests. Different prompts, checkpoints and hardware paths make the rows unsuitable for direct speed ranking.

## Failure and recovery

A TCP probe was able to confirm the worker header after an initial connection failure. A console relaunch produced CE-34878-0 once. Later runs succeeded, but the cause remains unresolved. Restarting the original app clears resident weights. Use Check-PS4.command before uploading and keep the app open for warm runs.

## Limits and next tests

The Mac maps the prefix for computation and reads the remote shard for transfer. The shared embedding also serves as the console output head. Adding both weight counts overstates unique capacity. The full model fits on the Mac. To demonstrate an actual gain, measure sustained Mac memory pressure, swap, device buffers and context costs, then compare a larger supported checkpoint against a Mac-only baseline. The current Q4i loader is specific to dense Qwen3.5-4B.

Pending hardware checks include Huihui split generation, persistent console cache, alternative layer placements, Metal performance and repeated console restarts.

## Reply budget

On the Mac, Huihui counted from 1 through 100 in a 390-token reply with 8,163 available. A separate short test stopped after 2 tokens with 8,170 available. The budget tests covered the last valid position and overflow. A later physical run exceeded 1,000 tokens.

## Sampling

Huihui 4B on the Mac generated two 300-token replies to “Write a short mystery about a missing clock in a Sydney train station.” Seeds 17 and 18 produced distinct texts at 14.11 and 13.96 tokens/s. Neither contained a duplicate sequence of 12 whitespace-separated words. Seed 17 reproduced the opening of a separate 96-token run. Two samples do not establish a general repetition rate.

The sampling worker returns 64 ID and score pairs, 512 bytes per generated position. The host protocol test uses stand-in GPU calls. It verified candidate ordering, skipped prompt projections, cache reload and framing. The [package validation log](../release-tests/sample-validation.txt) covers structure only. The following run subsequently verified sampled chat on hardware.


## Console sampling and multiline input

The terminal log showed 64-candidate sampling and weight reuse across seven requests at the 3/29 split. A warm 1,050-token reply reached 7.90 tokens/s with 578.3 ms to first token. A later 315-token reply took 38.54 seconds to start and generated at 7.59 tokens/s. The highest displayed rate, 10.05 tokens/s, came from just 13 tokens. These are observations from a single session with varying prompts.

The CLI treated separate lines of one pasted message as separate turns. Each turn replayed the growing history. The final two replies matched verbatim across turns. The within-reply repetition filter does not compare separate turns. Weight reuse alone does not prove a persistent cache hit after restarting the console. The log does not identify the exact checkpoint.

Run ./Test-Paste.command with the Mac reference model available to check manual multiline blocks, cancellation and simulated bracketed input.
