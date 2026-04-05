import requests
from pyspark.sql import SparkSession
from tree_builder import build_tree, collect_leaves
from bm25 import build_bm25_df
from retriever import retrieve

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL   = "claude-sonnet-4-20250514"


def rag_query(
    documents: list[str],
    query: str,
    api_key: str,
    spark: SparkSession = None,
    top_k: int = 5,
) -> str:
    if spark is None:
        spark = (
            SparkSession.builder
            .appName("VectorlessRAG")
            .getOrCreate()
        )

    # ── 1. Build node trees for all documents ────────────────
    node_map = {}
    for i, doc in enumerate(documents):
        nm = build_tree(doc, doc_id=f"doc{i}")
        node_map.update(nm)

    leaves = collect_leaves(node_map)
    if not leaves:
        return "No content could be parsed from the documents."

    # ── 2. Build BM25 index as a Spark DataFrame ─────────────
    bm25_df = build_bm25_df(spark, leaves)
    bm25_df.cache()   # reuse across queries in a session

    # ── 3. Retrieve top-k leaves with breadcrumb context ─────
    results = retrieve(query, bm25_df, node_map, spark, top_k)
    if not results:
        return "No relevant content found for your query."

    context_block = "\n\n---\n\n".join(
        f"[{i+1}]\n{r['context']}"
        for i, r in enumerate(results)
    )

    # ── 4. Call Claude ────────────────────────────────────────
    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the context below. Each block starts with a breadcrumb trail showing "
        "where in the document it came from. If the answer isn't in the "
        "context, say so.\n\n"
        f"CONTEXT:\n{context_block}"
    )

    response = requests.post(
        CLAUDE_API_URL,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
        },
        json={
            "model":      CLAUDE_MODEL,
            "max_tokens": 1024,
            "system":     system_prompt,
            "messages":   [{"role": "user", "content": query}],
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    return data["content"][0]["text"]