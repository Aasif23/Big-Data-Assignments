from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import Row
from pyspark.sql.types import StructType, StructField, StringType
from collections import Counter
import re
import os
import math

spark = SparkSession.builder \
    .appName("Q11_TFIDF") \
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

STOP_WORDS = set([
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "dare",
    "ought", "used", "it", "its", "my", "your", "his", "her", "our",
    "their", "this", "that", "these", "those", "i", "me", "we", "us",
    "you", "he", "she", "they", "them", "what", "which", "who", "whom",
    "so", "than", "too", "very", "just", "because", "as", "until", "while",
    "not", "no", "nor", "if", "then", "else", "when", "up", "out", "about",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "same", "how", "all", "both", "each", "few", "more", "most",
    "other", "some", "such", "only", "own", "also", "back", "even", "still",
    "new", "old", "s", "t", "ll", "d", "m", "re", "ve", "don", "didn",
    "doesn", "hadn", "hasn", "haven", "isn", "wasn", "weren", "won", "wouldn"
])

def preprocess_text(text):
    if text is None:
        return []

    start_markers = [
        "*** START OF THIS PROJECT GUTENBERG",
        "*** START OF THE PROJECT GUTENBERG",
        "***START OF THIS PROJECT GUTENBERG",
        "***START OF THE PROJECT GUTENBERG"
    ]
    end_markers = [
        "*** END OF THIS PROJECT GUTENBERG",
        "*** END OF THE PROJECT GUTENBERG",
        "***END OF THIS PROJECT GUTENBERG",
        "***END OF THE PROJECT GUTENBERG",
        "End of Project Gutenberg",
        "End of the Project Gutenberg"
    ]

    text_lower = text.lower()
    start_idx = 0
    for marker in start_markers:
        idx = text_lower.find(marker.lower())
        if idx != -1:
            nl = text.find("\n", idx)
            start_idx = nl + 1 if nl != -1 else idx + len(marker)
            break

    end_idx = len(text)
    for marker in end_markers:
        idx = text_lower.find(marker.lower(), start_idx)
        if idx != -1:
            end_idx = idx
            break

    content = text[start_idx:end_idx].lower()
    content = re.sub(r"[^a-z\s]", " ", content)
    words = content.split()
    words = [w for w in words if w not in STOP_WORDS and len(w) > 2]
    return words

preprocess_udf = F.udf(preprocess_text)
books_processed = books_df.withColumn("words", preprocess_udf(F.col("text")))

books_data = books_processed.select("file_name", "words").collect()
total_docs = len(books_data)
print(f"Total documents: {total_docs}")

book_tfs = {}
book_word_counts = {}

for row in books_data:
    fname = row["file_name"]
    words = row["words"] if row["words"] else []
    wc = Counter(words)
    total_w = len(words) if words else 1
    book_word_counts[fname] = wc
    book_tfs[fname] = {w: c / total_w for w, c in wc.items()}

doc_freq = Counter()
for fname, wc in book_word_counts.items():
    for w in wc.keys():
        doc_freq[w] += 1

idf = {w: math.log(total_docs / df) for w, df in doc_freq.items()}

book_tfidf = {}
for fname, tf_dict in book_tfs.items():
    book_tfidf[fname] = {w: tf * idf.get(w, 0) for w, tf in tf_dict.items()}

print("TF-IDF done.")

sample_book = "10.txt"
if sample_book in book_tfidf:
    top_words = sorted(book_tfidf[sample_book].items(), key=lambda x: x[1], reverse=True)[:15]
    print(f"\nTop 15 TF-IDF words for {sample_book}:")
    for w, sc in top_words:
        print(f"  {w}: {sc:.6f}")

def cosine_sim(v1, v2):
    common = set(v1.keys()) & set(v2.keys())
    if not common:
        return 0.0
    dot = sum(v1[w] * v2[w] for w in common)
    n1 = math.sqrt(sum(x ** 2 for x in v1.values()))
    n2 = math.sqrt(sum(x ** 2 for x in v2.values()))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)

target_book = "10.txt"
if target_book in book_tfidf:
    sims = []
    tvec = book_tfidf[target_book]
    for fname, vec in book_tfidf.items():
        if fname != target_book:
            s = cosine_sim(tvec, vec)
            sims.append((fname, s))

    sims.sort(key=lambda x: x[1], reverse=True)
    print(f"\nTop 5 similar books to '{target_book}':")
    for fname, s in sims[:5]:
        print(f"  {fname}: {s:.6f}")

    sim_rows = [Row(book=fn, cosine_similarity=float(sc)) for fn, sc in sims[:10]]
    sim_df = spark.createDataFrame(sim_rows)
    print("\nTop 10 (DataFrame):")
    sim_df.show(10, truncate=False)
else:
    print(f"'{target_book}' not found. Available: {list(book_tfidf.keys())[:5]}")

spark.stop()
