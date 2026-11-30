# History compaction plan

Implement automatic history compaction in `localcode.py`. Keep the configured Ollama context window, including the 32K default. Reduce the history sent to Ollama as a conversation grows. Use Python 3.9+ and the standard library.

## Build the request payload

1. Keep `Agent.messages` as the transcript used by `/export` and `/copy`. In `Agent.chat_once`, assemble a separate message list for the Ollama request. Include the system prompt, current repo map, plan-mode note, and any retry prompt. Compact this list before calling Ollama.
2. Track the start of each real request in `Agent.run`, when it appends `user_input`. Use those boundaries to separate completed requests from the active request. Verification diagnostics, retry notes, and text-format tool results can also have the `user` role. Clear the boundary tracking in `Agent.reset`.
3. Estimate the size of the outgoing request, including tool schemas, any JSON response schema, and message content. A simple byte-based estimate with per-message overhead is sufficient for the first version. Start compaction at about 75% of `NUM_CTX` and aim for 60% to leave room for generation and new tool results. Keep `ctx_used` based on Ollama's reported stats.

## Compact in this order

1. **Completed requests.** Replace the oldest complete requests with a bounded recap of the original request and its final outcome, using short excerpts. Mark incomplete outcomes as such. Prefer to keep the two most recent completed requests intact when they fit. Build the recap locally from the original transcript so compaction adds zero model calls. Place it before the retained history and label it as earlier conversation context.
2. **Older tool output in the active request.** If the request is still large, shorten older shell, search, and diff results first. Preserve the tool name, file paths or command status when available, and a short excerpt. Mark shortened output so the model knows it can request the source again. Keep each result in its original role and preserve its matching assistant tool call, including when an assistant turn made multiple calls. Apply the same treatment to text-format tool results.
3. **Current work.** Keep the active user prompt, verification diagnostics and outstanding requirements, the latest relevant source reads, and the two most recent tool exchanges intact. Preserve message order and all system instructions. If protected content still exceeds the estimated budget, report that it is too large and ask for a narrower request or less source at once. Leave the transcript available for review and export.

Print a short notice when the payload is compacted. Keep the existing stream handling, direct-tool format, edit approvals, and verification loop in place.

## Verify before finishing

- A short conversation sends the same messages as before. A long conversation sends a smaller payload with the latest user prompt still verbatim. Confirm that compaction leaves `Agent.messages` unchanged.
- In a multi-file scratch task, exercise a native tool turn with multiple results, a text-format tool result, and a failed verification followed by repair. Confirm that retained tool calls and results stay paired and that the model still sees the relevant code and failure diagnostics.
- Check that `/export` includes the full visible transcript, `/copy` returns the latest visible answer, and `/clear` clears the compaction state. Check that an oversized active request produces the intended message.
- Use manual smoke checks and `git diff --check`. Follow the repository's instruction to defer unit tests.
