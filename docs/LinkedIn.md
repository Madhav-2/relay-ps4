I got my MacBook Air and PlayStation 4 to run one language model together.

The first answer I checked was one word. “Canberra.”

I asked Qwen3.5-4B the capital of Australia twice. The first time, my Mac ran all 32 layers. The second time, the Mac ran the first three layers and sent the intermediate numbers over my home network. The PS4 GPU ran the remaining 29 layers and returned the next token. Both runs gave the same answer.

I called the project Relay.

Getting the two devices to talk was only part of it. I adapted Garlic LLM’s GPU engine so the PS4 could start partway through the model, load its share of the weights and keep its own inference state.

Before trying real chat, I used a synthetic test to check the math. Across 1,986,560 output scores, the split run matched the full PS4 run exactly. That result applies to the test fixture. For the pretrained model, I compared the text.

The most useful result was finding out where the time went. In a warm benchmark, my Mac spent about 25 ms per token on its layers. The round trip, including PS4 computation, took about 151 ms.

I then optimized the Mac’s quantized matrix calculations using ARM NEON. On the same short Mac-only benchmark, median generation speed rose from 4.99 to 12.06 tokens per second.

One bug was entirely my own. When replies stopped mid-sentence, I found a 128-token limit I’d left in the test launcher. Relay now uses the space left after counting the conversation.

Longer replies revealed another issue. The model sometimes repeated entire paragraphs. I built a new worker that sends the Mac 64 possible next tokens and their scores in 512 bytes, so I can adjust sampling on the Mac. On hardware, a 1,050-token reply ran at 7.90 tokens per second. That test also revealed a much simpler bug. One multiline paste became seven separate requests, so I added a way to submit the whole message at once.

For this model, I’d use the Mac alone for speed. The question I’m working on next is whether the PS4 can help me run a model that won’t fit comfortably on the Mac alone.

I’ve published the source, build instructions and test results here.

https://github.com/Madhav-2/relay-ps4

#AppleSilicon #DistributedComputing #MachineLearning #PS4 #OpenSource
