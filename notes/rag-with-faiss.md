# Notes: retrieval-augmented agent with sentence embeddings and FAISS

## Pipeline in this project
Observe the query, reason about the device category, act by retrieving from the knowledge base, respond with a fix and a trace.

1. **Clean the query** (`clean_text()`), the same way the index text was cleaned.
2. **`category_tool` (Reason):** keyword matching assigns a device category such as lighting, thermostat, camera or lock.
3. **`retrieval_tool` (Act):** encode the query with `all-MiniLM-L6-v2` (384-dimensional embeddings) and search a FAISS `IndexFlatIP` index for the top 3 issues. Vectors are normalized so inner product equals cosine similarity.
4. **Confidence threshold (0.6):** below it, the agent says "no confident match" instead of guessing.
5. **Gradio UI** shows the suggested fix, related issues and the full reasoning trace.

## Key ideas
- **Embeddings** map text to vectors where similar meaning is close, so "my bulb keeps flickering" can match "Light Not Turning On" without shared keywords.
- **all-MiniLM-L6-v2** is a distilled Transformer encoder trained with contrastive learning on sentence pairs.
- **FAISS** does fast nearest-neighbour search. `IndexFlatIP` is exact; `IndexIVFFlat` is the approximate option for larger collections (1000+ entries).
- **ReAct** interleaves a reasoning step with a tool action and makes the agent's decisions visible.

## Debugging lesson
Retrieval scores were lower than expected because `clean_text()` was applied when building the index but not to incoming queries, so the two embeddings came from differently formatted text. Tracing the full pipeline from ingestion to retrieval found it. Lesson: apply identical preprocessing on both sides of a retrieval system.

A second bug: `extract_issues_from_guide()` collapsed whole JSON sections into one issue-resolution pair, which lost multi-step structure. Display text should also not go through the query cleaner.

## Limits and next steps
- 40 issue-resolution pairs; static knowledge base.
- Keyword category matching misses unusual phrasing (for example "hub not syncing").
- No conversation memory and no generative answers.
- Next: add a generative LLM layer over the retrieved fix, grow the knowledge base, and use `IndexIVFFlat` at scale.
