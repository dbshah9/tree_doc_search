from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from node import Node

def get_ancestor_chain(node_id: str, node_map: dict, max_levels: int = 3) -> list[str]:
    """Walk up parentId links and collect ancestor text (headings)."""
    chain   = []
    current = node_map.get(node_id)
    steps   = 0
    while current and current.parent_id and steps < max_levels:
        parent = node_map.get(current.parent_id)
        if parent and parent.text.strip():
            chain.insert(0, parent.text.strip())
        current = parent
        steps  += 1
    return chain


def retrieve(
    query: str,
    bm25_df: DataFrame,
    node_map: dict,
    spark: SparkSession,
    top_k: int = 5,
) -> list[dict]:
    """
    Score all leaves against `query` using the pre-built BM25 DataFrame.
    Returns top_k results with breadcrumb context.
    """
    from bm25 import tokenize

    query_terms = list(set(tokenize(query)))
    if not query_terms:
        return []

    # filter BM25 table to query terms only, then sum scores per leaf
    query_df = spark.createDataFrame(
        [(t,) for t in query_terms], ["term"]
    )

    scored = (
        bm25_df
        .join(query_df, on="term")
        .groupBy("leaf_id")
        .agg(F.sum("bm25").alias("score"))
        .filter(F.col("score") > 0)
        .orderBy(F.col("score").desc())
        .limit(top_k)
    )

    results = []
    for row in scored.collect():
        leaf   = node_map.get(row["leaf_id"])
        if not leaf:
            continue
        ancestors  = get_ancestor_chain(leaf.id, node_map)
        breadcrumb = " > ".join(ancestors) + "\n" if ancestors else ""
        results.append({
            "score":   row["score"],
            "context": breadcrumb + leaf.text,
        })

    return results