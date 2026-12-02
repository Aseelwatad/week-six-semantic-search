# week-six-semantic-search

# Week 6 – Semantic Search vs. Keyword Search

## Overview

During Week 6, I worked on understanding how search systems retrieve relevant information using two different approaches: Semantic Search and Keyword Search.

The main goal of this week is to understand the differences between these approaches, how they represent text, and how their performance can be evaluated using the same set of test queries.

## Work Completed

### 1. Sentence Embeddings

- Prepared seven example sentences as the original document collection.
- Used a pre-trained Sentence Transformer model to convert sentences into numerical vectors (embeddings).
- Explored how embeddings represent the meaning and context of sentences.

### 2. Cosine Similarity

- Calculated cosine similarity between sentence embeddings.
- Compared sentences based on their semantic similarity.
- Observed how sentences with similar meanings can have high similarity scores even when they contain different words.

### 3. Test Queries

- Created 20 test queries based on the seven original sentences.
- Assigned an Expected ID to each query to identify the correct document.
- Prepared the test dataset for evaluating both search approaches.

### 4. Keyword Search Baseline

- Used TF-IDF to convert the original sentences into vectors based on word importance.
- Implemented a keyword search function using cosine similarity.
- Ranked documents according to their similarity scores.
- Retrieved the top three results for a sample query.

### 5. Research Note

Explored when semantic search can be more effective than keyword search and discussed the advantages and limitations of both approaches, including the possibility of combining them through Hybrid Search.

## Tools and Libraries

- Python
- Pandas
- Sentence Transformers
- Scikit-learn
- Jupyter Notebook

## Key Observations

Keyword search depends on word matching and word importance, while semantic search focuses on meaning and context.

The keyword search experiment showed that sentences containing the same words may receive similar scores even when their meanings are different.

## Next Steps

- Evaluate both search approaches using the 20 test queries.
- Compare the retrieved results with the expected document IDs.
- Calculate evaluation metrics.
- Analyze the performance of both approaches and summarize the final results.
