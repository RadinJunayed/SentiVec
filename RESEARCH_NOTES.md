# Research and Reproducibility Notes

This file records implementation details and limitations identified by inspecting the supplied notebook. These notes are intentionally explicit so that reported results are not overstated.

## 1. Evaluation ground truth is constructed from the retrieval system

The notebook's `get_ground_truth_relevant()` function searches the training index using the held-out query embedding, then defines the first 50 retrieved training reviews with the same ground-truth sentiment label as relevant. The evaluation then compares retrieval results against this set.

This is not an independently annotated relevance ground truth. It is a pseudo-relevance set derived from the same embedding/index retrieval process being evaluated. In addition, the sentiment-aware method filters by the same binary sentiment label used to construct the relevant set. This design structurally favors sentiment-filtered retrieval and makes the reported gain unsuitable as standalone evidence that users receive more relevant reviews.

**Recommended future evaluation:** create query–document relevance judgments independently of the retrieval system (for example, human relevance annotations or a separately defined relevance protocol), use identical judgments for every index and approach, and report confidence intervals across queries.

## 2. Query sentiment model and fallback behavior

The notebook uses `distilbert-base-uncased-finetuned-sst-2-english` to infer positive/negative query sentiment. If inference fails in the retrieval function, the code defaults to `positive`. This can silently bias results toward positive reviews. A production implementation should surface the error or disable filtering rather than silently choose a class.

## 3. Similarity score conversion

The notebook normalizes embeddings and uses FAISS L2 distance, converting distance to a displayed score with `1 - (distance / 2)`. For unit-normalized vectors, squared L2 distance is related to cosine similarity by `d² = 2 - 2 cos(θ)`. FAISS `IndexFlatL2` returns squared L2 distances, so this conversion is mathematically consistent for normalized vectors, subject to numerical precision.

## 4. Runtime and latency

The saved latency values are environment-specific. The notebook's latency measurements include different operations depending on the retrieval path; they should not be treated as portable production benchmarks. A controlled benchmark should use warm-up runs, repeated trials, identical hardware, and a clearly defined timing boundary.

## 5. Dashboard assets

The notebook generates FAISS index files, normalized embeddings, and a processed CSV for the dashboard. These generated assets are not bundled in this source repository. The Streamlit app therefore requires the notebook-generated files to exist at the paths expected by the app.

## 6. Credential hygiene

The original notebook contained a hard-coded ngrok authentication credential. The repository copy has been sanitized to read the credential from the `NGROK_AUTH_TOKEN` environment variable, and the corresponding saved output was cleared. If the original credential was real, revoke/rotate it in the ngrok account because it was exposed in the uploaded notebook. Never commit API keys, access tokens, or credentials.

## 7. Dataset and third-party terms

The Kaggle dataset page lists its license as “Other (specified in description).” Do not assume the dataset is MIT-licensed. This repository excludes the dataset file and provides a source link instead. Check the Kaggle dataset description and the original Large Movie Review Dataset terms before reuse or redistribution.
