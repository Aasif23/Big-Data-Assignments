# CSL7110 Assignment 1 - MapReduce and Apache Spark

## Structure

```
├── WordCount.java            # Hadoop MapReduce WordCount (Q1-Q9)
├── spark_q10_metadata.py     # Book metadata extraction & analysis
├── spark_q11_tfidf.py        # TF-IDF calculation & book similarity
├── spark_q12_network.py      # Author influence network
```

## Setup

### Hadoop
- Single-node cluster setup: https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-common/SingleCluster.html
- Java required

### Spark
- Install PySpark: `pip install pyspark`
- Dataset: Project Gutenberg books (D184MB zip), unzipped into a local directory

## How to Run

### WordCount (Hadoop)
```
javac -classpath $(hadoop classpath) -d . WordCount.java
jar cf WordCount.jar WordCount*.class
hadoop fs -copyFromLocal 200.txt
hadoop jar WordCount.jar WordCount 200.txt output/
hadoop fs -getmerge output/ output.txt
```

### Spark
Run each `.py` file. Make sure `BOOKS_DIR` points to where the unzipped text files are.
