# RAG Mini Project

## Setup
pip install -r requirements.txt  
Set OPENAI_API_KEY environment variable.

## Architecture
Text documents → Chunking → Embeddings → FAISS → Retrieval → LLM.

## Chunking Strategy
Used ~300-word chunks to preserve semantic meaning while enabling efficient retrieval.

## Prompts

### Initial Prompt
Answer the question using only the retrieved context. If the answer is not present, say "I don't know".

### Improved Prompt
Answer using only the provided context.
- Do not use prior knowledge
- If information is missing, say "Not found in the documents"
- Respond in bullet points

The improved prompt reduces hallucination and improves clarity.

## Evaluation

| Question | Result |
|--------|--------|
| Refund period | ✅ |
| Refund processing time | ✅ |
| International shipping | ⚠️ |
| CEO name | ❌ |

## Edge Case Handling
When information is not present, the system responds with a clear fallback instead of hallucinating.

## Improvements
Add reranking and a larger evaluation set with more time.
