from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType
import re
import os

spark = SparkSession.builder \
    .appName("Q12_AuthorNetwork") \
    .master("local[*]") \
    .getOrCreate()

BOOKS_DIR = "/content/books/"

file_data = []
for fname in os.listdir(BOOKS_DIR):
    if fname.endswith(".txt"):
        filepath = os.path.join(BOOKS_DIR, fname)
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        file_data.append((fname, text))

schema = StructType([
    StructField("file_name", StringType(), True),
    StructField("text", StringType(), True)
])

books_df = spark.createDataFrame(file_data, schema=schema)
books_df.cache()

def extract_author(text):
    if text is None:
        return None
    m = re.search(r"Author:\s*(.+?)(?:\r?\n)", text)
    return m.group(1).strip() if m else None

def extract_release_date(text):
    if text is None:
        return None
    m = re.search(r"(?:Release Date|Posting Date):\s*(.+?)(?:\[|\r?\n)", text)
    return m.group(1).strip() if m else None

def extract_year(date_str):
    if date_str is None:
        return None
    m = re.search(r"(\d{4})", date_str)
    return int(m.group(1)) if m else None

author_udf = F.udf(extract_author, StringType())
date_udf = F.udf(extract_release_date, StringType())
year_udf = F.udf(extract_year)

enriched = books_df \
    .withColumn("author", author_udf(F.col("text"))) \
    .withColumn("release_date", date_udf(F.col("text"))) \
    .withColumn("release_year", year_udf(date_udf(F.col("text"))))

author_year_df = enriched.filter(
    F.col("author").isNotNull() & F.col("release_year").isNotNull()
).select("file_name", "author", "release_year") \
 .withColumn("release_year", F.col("release_year").cast("int"))

print("Books with author + year:")
author_year_df.show(10, truncate=50)

X = 5

a1 = author_year_df.alias("a1")
a2 = author_year_df.alias("a2")

influence_edges = a1.join(a2,
    (F.col("a1.author") != F.col("a2.author")) &
    (F.col("a1.release_year") < F.col("a2.release_year")) &
    (F.col("a2.release_year") - F.col("a1.release_year") <= X),
    "inner"
).select(
    F.col("a1.author").alias("author1"),
    F.col("a2.author").alias("author2")
).distinct()

print(f"\nInfluence edges (window = {X} years):")
influence_edges.show(20, truncate=50)
print(f"Total edges: {influence_edges.count()}")

out_degree = influence_edges.groupBy("author1") \
    .agg(F.countDistinct("author2").alias("out_degree")) \
    .orderBy(F.desc("out_degree"))

print("\nTop 5 by Out-Degree (influenced others):")
out_degree.show(5, truncate=50)

in_degree = influence_edges.groupBy("author2") \
    .agg(F.countDistinct("author1").alias("in_degree")) \
    .orderBy(F.desc("in_degree"))

print("\nTop 5 by In-Degree (influenced by others):")
in_degree.show(5, truncate=50)

total_authors = author_year_df.select("author").distinct().count()
total_edges = influence_edges.count()
print(f"\nNetwork stats:")
print(f"  Unique authors: {total_authors}")
print(f"  Total edges: {total_edges}")
if total_authors > 0:
    print(f"  Avg edges/author: {total_edges / total_authors:.2f}")

spark.stop()
