import math
import re
from collections import Counter
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, FloatType, MapType, LongType
)

BM25_K1 = 1.5
BM25_B  = 0.75

def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return [t for t in text.split() if t]


# ── Spark UDFs ────────────────────────────────────────────────

@F.udf(MapType(StringType(), LongType()))
def udf_term_freq(text):
    if not text:
        return {}
    return dict(Counter(tokenize(text)))

@F.udf(LongType())
def udf_token_count(text):
    if not text:
        return 0
    return len(tokenize(text))


def build_bm25_df(spark: SparkSession, leaves: list):
    """
    Given a list of Node objects (leaves), return a Spark DataFrame
    with BM25 scores pre-computed per (leaf_id, term).

    Schema:
        leaf_id   STRING
        term      STRING
        bm25      FLOAT
    """
    # ── 1. base leaf dataframe ────────────────────────────────
    rows = [(n.id, n.text, n.parent_id) for n in leaves]
    leaf_df = spark.createDataFrame(rows, ["leaf_id", "text", "parent_id"])

    leaf_df = (
        leaf_df
        .withColumn("tf_map",    udf_term_freq("text"))
        .withColumn("doc_len",   udf_token_count("text"))
    )

    # ── 2. explode to (leaf_id, term, term_freq) ─────────────
    term_df = (
        leaf_df
        .select("leaf_id", "doc_len",
                F.explode("tf_map").alias("term", "raw_tf"))
    )

    # ── 3. document frequency: how many docs contain each term
    df_counts = (
        term_df
        .groupBy("term")
        .agg(F.count("leaf_id").alias("df"))
    )

    N       = leaf_df.count()
    avg_len = leaf_df.agg(F.avg("doc_len")).collect()[0][0] or 1.0

    # ── 4. join & compute BM25 ────────────────────────────────
    joined = term_df.join(df_counts, on="term")

    k1, b = BM25_K1, BM25_B

    bm25_df = joined.withColumn(
        "bm25",
        (
            F.log(
                (F.lit(N) - F.col("df") + 0.5) /
                (F.col("df") + 0.5) + 1
            ) *
            (
                F.col("raw_tf") * F.lit(k1 + 1) /
                (
                    F.col("raw_tf") +
                    F.lit(k1) * (
                        F.lit(1 - b) +
                        F.lit(b) * F.col("doc_len") / F.lit(avg_len)
                    )
                )
            )
        ).cast(FloatType())
    ).select("leaf_id", "term", "bm25")

    return bm25_df