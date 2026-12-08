# News Semantic Search Using Different Embedding Models

## 1. Project Overview

This project focuses on building and evaluating a semantic search system for news articles using different text embedding techniques.

The main idea is to retrieve relevant news articles based on the meaning of a user's query rather than relying only on exact keyword matching.

I implemented two different embedding approaches using the same dataset:

- Sentence Transformer (all-MiniLM-L6-v2) with text chunking.
- GloVe word embeddings with mean pooling and without chunking.

I also experimented with metadata filtering to investigate whether automatically identifying the category of a query before searching could improve retrieval performance.

All approaches were evaluated using the same 30 test queries and the same ground truth article IDs.

## 2. Project Objectives

- Understand how different embedding models represent textual data.
- Apply semantic search to a real-world news dataset.
- Handle long articles using token-based chunking.
- Store and retrieve embeddings using ChromaDB.
- Experiment with automatic category detection and metadata filtering.
- Compare contextual embeddings with static word embeddings.
- Evaluate retrieval performance using Recall@1 and Recall@3.
- Identify retrieval limitations and possible improvements.

## 3. Dataset

The dataset contains news articles belonging to five different categories.

Each record originally contains two columns:

- **Text:** The full content of the news article.
- **Label:** The numerical category of the article.

### Dataset Categories

| Label | Category |
|---|---|
| 0 | Politics |
| 1 | Sports |
| 2 | Technology |
| 3 | Entertainment |
| 4 | Business |

### Dataset Statistics

| Description | Value |
|---|---:|
| Original articles | 2,225 |
| Missing values | 0 |
| Duplicate articles removed | 98 |
| Unique articles | 2,127 |
| Number of categories | 5 |
| Generated chunks | 6,994 |
| Evaluation queries | 30 |

### Data Preparation

Before generating embeddings, I inspected the dataset, checked for missing values, removed duplicate articles, and assigned a unique Article_ID to each article.

The same prepared dataset and article IDs were used in both notebooks to maintain consistency during evaluation.

## 4. Tools and Technologies

- Python
- Pandas
- NumPy
- Sentence Transformers
- Gensim
- ChromaDB
- Regular Expressions
- Jupyter Notebook
- Visual Studio Code
- GitHub

## 5. Experiment 1: Sentence Transformer Semantic Search

### Embedding Model

The first approach uses the pre-trained `all-MiniLM-L6-v2` Sentence Transformer model.

| Model Property | Value |
|---|---|
| Model | all-MiniLM-L6-v2 |
| Embedding type | Contextual |
| Embedding dimension | 384 |
| Maximum sequence length | 256 tokens |
| Fine-tuning | Not applied |
| Similarity metric | Cosine Similarity |

The model generates dense vector representations that capture semantic relationships and contextual information.

### Text Chunking

Since news articles can exceed the maximum sequence length of the model, I divided the articles into smaller overlapping chunks.

The chunking configuration was:

- Chunk size: 200 tokens.
- Overlap: 40 tokens.
- Step size: 160 tokens.

The overlap helps preserve information between consecutive chunks and reduces the possibility of losing important context at chunk boundaries.

After chunking, the original 2,127 articles produced 6,994 text chunks.

### Embedding Generation

Each chunk was converted into a 384-dimensional embedding using the Sentence Transformer model.

The embeddings were normalized before being stored in the vector database.

Final embedding shape:

`(6994, 384)`

### Vector Database

ChromaDB was used as a persistent vector database.

Each stored chunk contains:

- Chunk_ID
- Article_ID
- Text
- Label
- Embedding

Cosine distance was configured as the distance metric for similarity search.

### Semantic Search Process

The search process follows these steps:

1. Receive a user query.
2. Generate a query embedding using MiniLM.
3. Search the ChromaDB collection.
4. Retrieve the 20 nearest candidate chunks.
5. Remove repeated article IDs from the retrieved results.
6. Return the top-K unique articles.

Since multiple chunks may belong to the same article, removing duplicate article IDs is necessary to avoid returning the same article multiple times.

### Evaluation Results

| Metric | Result |
|---|---:|
| Recall@1 | 73.33% |
| Recall@3 | 93.33% |
| Correct articles at Rank 1 | 22/30 |
| Correct articles within Top 3 | 28/30 |
| Failed Top 3 queries | 2 |

The results show that the Sentence Transformer approach performed well on the selected evaluation queries, especially when retrieving the top three articles.

## 6. Experiment 2: Metadata-Filtered Semantic Search

After implementing the original semantic search system, I tested an additional approach using article categories as metadata filters.

The purpose of this experiment was to investigate whether reducing the search space to a relevant category could improve retrieval performance.

### Automatic Category Detection

Instead of manually providing the category of each query, I implemented automatic category detection using the same Sentence Transformer model.

The five category names were converted into embeddings.

When a user enters a query:

1. The query is converted into an embedding.
2. Cosine similarity is calculated between the query embedding and the five category embeddings.
3. The category with the highest similarity is selected.
4. ChromaDB searches only within articles belonging to the predicted category.
5. The top-K unique articles are returned.

The expected category was used only for evaluation, not as an input to the search process.

This experiment reused the original article chunk embeddings without generating new embeddings.

### Evaluation Results

| Metric | Original Search | Metadata-Filtered Search |
|---|---:|---:|
| Recall@1 | 73.33% | 53.33% |
| Recall@3 | 93.33% | 73.33% |
| Failed Top 3 queries | 2 | 8 |
| Category Accuracy | N/A | 76.67% |

The category detection method correctly classified 23 out of 30 queries.

### Category Detection Performance

| Category | Correct Predictions | Accuracy |
|---|---:|---:|
| Politics | 6/6 | 100% |
| Sports | 5/6 | 83.33% |
| Technology | 4/6 | 66.67% |
| Entertainment | 4/6 | 66.67% |
| Business | 4/6 | 66.67% |

### Error Analysis

The metadata-filtered approach performed worse than the original semantic search approach.

The main identified problem was incorrect category prediction combined with hard metadata filtering.

For example:

**Query:**

How did video games benefit the Blu-ray disc format?

- Expected category: Technology.
- Predicted category: Entertainment.

Because the predicted category was incorrect, the relevant article was excluded from the search space before semantic retrieval.

Seven out of the eight failed Top 3 queries had incorrect category predictions. The remaining query failed despite having the correct category.

This experiment showed that metadata filtering depends heavily on the quality of the category detection method.

Possible improvements include using more descriptive category representations, searching within multiple predicted categories, or disabling the filter when category prediction is uncertain.

## 7. Experiment 3: GloVe Semantic Search Without Chunking

The second notebook explores a different embedding technique using GloVe (Global Vectors for Word Representation).

Unlike Sentence Transformers, GloVe generates static word embeddings. Each known word has a fixed vector representation regardless of its surrounding context.

### Embedding Model

| Model Property | Value |
|---|---|
| Model | glove-wiki-gigaword-50 |
| Embedding type | Static word embeddings |
| Embedding dimension | 50 |
| Text representation | Mean Word Embeddings |
| Chunking | Not applied |
| Fine-tuning | Not applied |
| Similarity metric | Cosine Similarity |

The model was loaded using the Gensim library.

### Text Representation

In this experiment, each complete article was represented using a single embedding instead of dividing it into chunks.

The text embedding function performs the following steps:

1. Convert the text to lowercase.
2. Tokenize the text using regular expressions.
3. Retrieve the GloVe vector of each known word.
4. Ignore words that are not available in the model vocabulary.
5. Calculate the mean of the word vectors.
6. Normalize the resulting embedding.

This technique is known as Mean Word Embeddings or Mean Pooling.

The same function was used to generate embeddings for both articles and search queries.

No stop word removal or TF-IDF weighting was applied.

### Embedding Generation

Each of the 2,127 news articles was represented by one 50-dimensional vector.

Final embedding shape:

`(2127, 50)`

Unlike the Sentence Transformer experiment, this approach does not require token-based chunking or duplicate article removal during retrieval.

### Vector Storage

A separate ChromaDB collection was created for the GloVe embeddings.

This allowed both embedding approaches to use the same persistent database without mixing vectors from different models.

Each stored record contains:

- Article_ID
- Full article text
- Label
- GloVe embedding

### Semantic Search Process

1. Receive a user query.
2. Generate its GloVe embedding using mean pooling.
3. Calculate similarity through ChromaDB.
4. Retrieve the top-K most similar articles.

### Evaluation Results

| Metric | Result |
|---|---:|
| Recall@1 | 10.00% |
| Recall@3 | 33.33% |
| Correct articles at Rank 1 | 3/30 |
| Correct articles within Top 3 | 10/30 |
| Failed Top 3 queries | 20 |

The GloVe approach achieved lower retrieval performance compared to the Sentence Transformer approach.

## 8. Evaluation Methodology

To evaluate the retrieval system, I selected 30 articles from the prepared dataset, with six articles from each category.

A test query was prepared for each selected article, and its Article_ID was used as the ground truth.

The same queries and expected article IDs were used across all three experiments.

### Recall@1

Measures the proportion of queries where the expected article appears as the first retrieved result.

### Recall@3

Measures the proportion of queries where the expected article appears within the first three retrieved results.

For each query, the evaluation returns:

- 1 if the expected article is retrieved within the specified rank.
- 0 if the expected article is not retrieved within the specified rank.

The final score is calculated by averaging the results across all test queries.

Since each query has one designated ground truth article, these metrics are also equivalent to Hit@1 and Hit@3 in this evaluation.

## 9. Final Performance Comparison

| Feature | MiniLM | MiniLM + Metadata | GloVe |
|---|---:|---:|---:|
| Embedding dimension | 384 | 384 | 50 |
| Contextual embeddings | Yes | Yes | No |
| Chunking | Yes | Yes | No |
| Metadata filtering | No | Yes | No |
| Stored vectors | 6,994 | 6,994 (reused) | 2,127 |
| Recall@1 | 73.33% | 53.33% | 10.00% |
| Recall@3 | 93.33% | 73.33% | 33.33% |
| Failed Top 3 queries | 2 | 8 | 20 |

The original Sentence Transformer approach achieved the highest retrieval performance in both evaluation metrics.

Metadata filtering reduced Recall@1 and Recall@3 by 20 percentage points compared to the original approach.

The GloVe approach reduced the number and dimensionality of stored vectors but achieved significantly lower retrieval scores.

## 10. Discussion and Findings

### Contextual vs. Static Embeddings

Sentence Transformers generate representations based on contextual information, while GloVe provides fixed representations for individual words.

This difference may help explain why the Sentence Transformer approach was more effective at retrieving relevant articles in this experiment.

### Effect of Mean Pooling

Representing a complete article by averaging all its word vectors may reduce the importance of specific details.

Common words can also influence the resulting embedding because all included words receive equal weight.

During the GloVe search experiment, some retrieved articles had very high and closely grouped cosine similarity scores, even when the expected article was not retrieved.

This shows that a high similarity score does not necessarily indicate that the retrieved article is the correct result.

### Effect of Chunking

Chunking allows individual sections of long articles to be represented separately.

Without chunking, specific information may become less distinguishable when the entire article is compressed into a single vector.

However, both the embedding model and the chunking strategy were changed in the GloVe experiment. Therefore, the performance difference cannot be attributed to either factor independently.

### Effect of Metadata Filtering

Metadata filtering can reduce the search space, but incorrect category predictions can completely exclude relevant articles.

In this experiment, hard filtering introduced an additional dependency on category detection accuracy and reduced overall retrieval performance.

## 11. Project Structure

```text
news-semantic-search/
│
├── News_Semantic_Search.ipynb
├── News_Semantic_Search_GloVe.ipynb
├── df_file(2).csv
├── news_test_queries.csv
├── semantic_search_evaluation.csv
├── glove_search_evaluation.csv
└── README.md
```

### Notebook Description

**News_Semantic_Search.ipynb**

Contains dataset preparation, token-based chunking, Sentence Transformer embeddings, ChromaDB storage, semantic search, evaluation, and the metadata filtering experiment.

**News_Semantic_Search_GloVe.ipynb**

Contains GloVe embedding generation, full-article representation using mean pooling, ChromaDB storage, semantic search, evaluation, and performance comparison.

The persistent `news_chroma_db` directory is generated locally when running the notebooks and does not need to be uploaded to GitHub.

## 12. How to Run the Project

Install the required libraries:

```bash
pip install pandas numpy sentence-transformers chromadb gensim jupyter
```

Place the dataset and both notebooks in the same project directory.

Run `News_Semantic_Search.ipynb` first to prepare the dataset, generate the Sentence Transformer embeddings, and create the evaluation files.

Then run `News_Semantic_Search_GloVe.ipynb` to generate the GloVe embeddings and evaluate the second approach using the same test queries.

The pre-trained embedding models are downloaded when loaded for the first time.

## 13. Limitations

- The evaluation dataset contains only 30 test queries.
- Each query has one designated ground truth article, although other retrieved articles may also be relevant.
- Category detection uses simple category name embeddings.
- Hard metadata filtering may exclude relevant articles.
- GloVe mean pooling does not preserve word order or contextual word representations.
- Words outside the GloVe vocabulary are ignored.
- The Sentence Transformer approach retrieves a fixed number of candidate chunks before returning unique articles.
- Both the embedding model and chunking strategy were changed in the GloVe experiment.
- No model fine-tuning was performed.
- Retrieval latency was not formally evaluated.

## 14. Future Improvements

- Use more detailed category descriptions for automatic category detection.
- Apply confidence-based metadata filtering.
- Search within the top two predicted categories instead of only one.
- Experiment with TF-IDF-weighted GloVe embeddings.
- Compare additional pre-trained embedding models.
- Evaluate the effect of chunking independently.
- Apply a cross-encoder reranking model.
- Compare semantic search with keyword-based retrieval.
- Increase the number and diversity of evaluation queries.
- Measure retrieval time and storage requirements.

## 15. Conclusion

Through this project, I explored how different embedding techniques and retrieval strategies affect semantic search performance on news articles.

The Sentence Transformer approach with overlapping chunks achieved the best results, with a Recall@1 of 73.33% and a Recall@3 of 93.33%.

The metadata filtering experiment showed that automatically restricting the search space does not always improve retrieval performance, especially when category prediction is inaccurate.

The GloVe experiment provided a simpler representation using one vector per article without chunking. However, its retrieval performance was lower than the original Sentence Transformer approach.

Overall, this project helped me understand the differences between contextual and static embeddings, the importance of text representation, and how evaluation metrics can be used to compare different retrieval approaches.

Based on the experimental results, the original Sentence Transformer approach was the most effective retrieval method for this dataset and evaluation setup.

## 16. References

- Sentence Transformers Documentation: https://www.sbert.net/
- MiniLM Model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- GloVe – Global Vectors for Word Representation: https://nlp.stanford.edu/projects/glove/
- GloVe Research Paper: https://aclanthology.org/D14-1162/
- Gensim Documentation: https://radimrehurek.com/gensim/
- ChromaDB Documentation: https://docs.trychroma.com/
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
