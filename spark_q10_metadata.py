from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType
import re
import os

spark = SparkSession.builder \
    .appName("Q10_Metadata") \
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
print(f"Loaded {books_df.count()} books")
books_df.show(5, truncate=50)

def extract_title(text):
    if text is None:
        return None
    m = re.search(r"Title:\s*(.+?)(?:\r?\n)", text)
    return m.group(1).strip() if m else None

def extract_release_date(text):
    if text is None:
        return None
    m = re.search(r"(?:Release Date|Posting Date):\s*(.+?)(?:\[|\r?\n)", text)
    return m.group(1).strip() if m else None

def extract_language(text):
    if text is None:
        return None
    m = re.search(r"Language:\s*(.+?)(?:\r?\n)", text)
    return m.group(1).strip() if m else None

def extract_encoding(text):
    if text is None:
        return None
    m = re.search(r"Character set encoding:\s*(.+?)(?:\r?\n)", text)
    return m.group(1).strip() if m else None

extract_title_udf = F.udf(extract_title, StringType())
extract_release_date_udf = F.udf(extract_release_date, StringType())
extract_language_udf = F.udf(extract_language, StringType())
extract_encoding_udf = F.udf(extract_encoding, StringType())

metadata_df = books_df \
    .withColumn("title", extract_title_udf(F.col("text"))) \
    .withColumn("release_date", extract_release_date_udf(F.col("text"))) \
    .withColumn("language", extract_language_udf(F.col("text"))) \
    .withColumn("encoding", extract_encoding_udf(F.col("text")))

metadata_df.select("file_name", "title", "release_date", "language", "encoding").show(10, truncate=50)

def extract_year(date_str):
    if date_str is None:
        return None
    m = re.search(r"(\d{4})", date_str)
    return int(m.group(1)) if m else None

extract_year_udf = F.udf(extract_year)

metadata_df = metadata_df.withColumn("release_year", extract_year_udf(F.col("release_date")))

print("\nBooks Released Per Year:")
books_per_year = metadata_df.filter(F.col("release_year").isNotNull()) \
    .groupBy("release_year") \
    .count() \
    .orderBy("release_year")
books_per_year.show(50)

print("\nMost Common Language:")
language_counts = metadata_df.filter(F.col("language").isNotNull()) \
    .groupBy("language") \
    .count() \
    .orderBy(F.desc("count"))
language_counts.show(10)
top_lang = language_counts.first()
if top_lang:
    print(f"Most common: {top_lang['language']} with {top_lang['count']} books")

print("\nAverage Title Length:")
avg_title_len = metadata_df.filter(F.col("title").isNotNull()) \
    .withColumn("title_length", F.length(F.col("title"))) \
    .agg(F.avg("title_length").alias("avg_title_length"))
avg_title_len.show()

spark.stop()
