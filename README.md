# SentiVec — Sentiment-Aware Semantic Review Retrieval

A semantic search system for IMDb movie reviews that combines sentence embeddings, FAISS vector search, and query-level sentiment inference to retrieve reviews aligned with both a user's meaning and the sentiment expressed in the query.

## Project overview

Unlike a standard sentiment-classification project, SentiVec is designed as a **review retrieval system**:

1. Clean and deduplicate the IMDb review text.
2. Encode reviews with `sentence-transformers/all-MiniLM-L6-v2`.
3. Build and compare four FAISS indexes.
4. Infer the sentiment of a natural-language search query with `distilbert-base-uncased-finetuned-sst-2-english`.
5. Optionally filter semantically retrieved candidates to the inferred sentiment.
6. Display ranked reviews in a Streamlit dashboard.

## Architecture

```text
IMDb review corpus
       |
Basic cleaning + duplicate removal
       |
Stratified 90/10 split
       |
SentenceTransformer: all-MiniLM-L6-v2
       |
L2-normalized review embeddings
       |
FAISS index comparison
  |       |       |       |
FlatL2   IVF     HNSW    IVF-PQ
       |
Natural-language query
       |
DistilBERT sentiment inference
       |
Semantic retrieval + optional sentiment filter
       |
Ranked review results
       |
Streamlit dashboard
```

## Dataset

**IMDb Dataset of 50K Movie Reviews**

- Source: [Kaggle — IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- Expected file: `IMDB Dataset.csv`
- Expected columns: `review`, `sentiment`
- Dataset description: 50,000 English-language reviews with positive/negative sentiment labels.

The dataset is not included in this repository. Download it from Kaggle and place `IMDB Dataset.csv` in the project root, or update `DATASET_PATH` in the notebook to match your local path.

**Dataset licensing:** Kaggle lists the dataset license as “Other (specified in description).” Check the dataset page and its underlying source terms before redistributing the data. This repository does not grant rights to the IMDb review text.

## Repository structure

```text
SentiVec/
├── README.md
├── RESEARCH_NOTES.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── Sentiment_Aware_Review_Finder.ipynb
└── app/
    └── app.py
```

## Models and components

| Component | Implementation |
|---|---|
| Text embeddings | `all-MiniLM-L6-v2` |
| Query sentiment classifier | `distilbert-base-uncased-finetuned-sst-2-english` |
| Exact vector search | FAISS `IndexFlatL2` |
| Inverted-file search | FAISS `IndexIVFFlat` |
| Graph-based approximate search | FAISS `IndexHNSWFlat` |
| Compressed approximate search | FAISS `IndexIVFPQ` |
| Interactive interface | Streamlit |

Notebook index settings include IVF `nlist=100`, `nprobe=10`; HNSW `M=32`, `efConstruction=40`, `efSearch=16`; and IVF-PQ `nlist=100`, `m=8`, `nbits=8`.

## Reported evaluation results

The notebook evaluates 500 held-out review queries and reports the following results.

| Approach | FAISS index | mAP | MRR | Precision@10 | Recall@10 | Avg. latency |
|---|---:|---:|---:|---:|---:|---:|
| Without sentiment | FlatL2 | 0.2296 | 0.8646 | 0.7158 | 0.1471 | 16.53 ms |
| Without sentiment | IVF | 0.2266 | 0.8617 | 0.7132 | 0.1464 | 16.84 ms |
| Without sentiment | HNSW | 0.2326 | 0.8687 | 0.7182 | 0.1476 | 10.06 ms |
| Without sentiment | IVF-PQ | 0.0905 | 0.7177 | 0.4092 | 0.0843 | 9.53 ms |
| With sentiment | FlatL2 | **0.3809** | **0.9080** | **0.9080** | **0.1908** | 26.67 ms |
| With sentiment | IVF | 0.3751 | 0.9080 | 0.9080 | 0.1908 | 18.27 ms |
| With sentiment | HNSW | 0.3692 | 0.9080 | 0.9054 | 0.1897 | 17.48 ms |
| With sentiment | IVF-PQ | 0.1276 | 0.7703 | 0.4992 | 0.1038 | 17.51 ms |

These are the values saved in the supplied notebook outputs. They are not presented as independently reproduced or statistically validated results. See [RESEARCH_NOTES.md](RESEARCH_NOTES.md) for evaluation caveats.

## Run locally

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd SentiVec
```

### 2. Create an environment and install dependencies

```bash
python -m venv .venv
```

Activate it, then run:

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download the Kaggle dataset and place `IMDB Dataset.csv` in the project root. If it is stored elsewhere, edit `DATASET_PATH` in the notebook.

### 4. Run the notebook

Open:

```text
notebooks/Sentiment_Aware_Review_Finder.ipynb
```

Run the cells in order. The notebook builds the embeddings, indexes, evaluation outputs, and dashboard assets.

### 5. Launch the Streamlit dashboard

The notebook generates the dashboard assets. The Streamlit source is also provided at `app/app.py`. The dashboard expects the generated FAISS index files, embeddings, and processed review CSV in its working directory. Run Streamlit from the directory containing those generated assets and adjust paths if you keep the assets elsewhere:

```bash
streamlit run app/app.py
```

The notebook includes an optional ngrok tunnel cell. If you use it, provide your own `NGROK_AUTH_TOKEN` through an environment variable; never commit credentials.

## Reproducibility notes

- The notebook uses a stratified 90/10 train/test split with `random_state=42` after basic cleaning and exact duplicate removal.
- The saved notebook outputs reflect a previous execution environment. Runtime, package versions, and results can differ when rerun.
- The first run downloads pretrained models from their model repositories.
- FAISS approximate-index performance depends on index parameters and the environment.

## Citation

Dataset source: Lakshmipathi N., [IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). The Kaggle page points to the Large Movie Review Dataset by Maas et al. for further dataset information.

## License

The MIT license in this repository applies to the repository's original code and documentation only. It does not relicense the IMDb review dataset or third-party pretrained models. Refer to their respective terms.
