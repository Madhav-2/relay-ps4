My Mac and PS4 generated 1,050 tokens at 7.90 tokens/s. Then I spotted why one prompt got seven replies.

My Terminal client sent every nonempty line as a separate request. Each one replayed the chat history.

I added multiline paste.
