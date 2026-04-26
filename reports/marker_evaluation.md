# Marker Evaluation

## Metrics

| model | Recall@5 | Recall@10 | Precision@5 | Precision@10 | MAP@10 | Coverage@10 | cold_start_buyers | cold_start_suppliers | hybrid_alpha | hybrid_beta | hybrid_gamma | hybrid_delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | 0.5706 | 0.7328 | 0.1141 | 0.0733 | 0.3431 | 0.2764 | 0.0 | 0.3867 | 0.45 | 0.45 | 0.0 | 0.1 |
| collaborative_nmf | 0.5519 | 0.6814 | 0.1104 | 0.0681 | 0.3142 | 0.0625 | 0.0 | 0.3867 | 0.45 | 0.45 | 0.0 | 0.1 |
| text_bm25 | 0.4317 | 0.6499 | 0.0863 | 0.065 | 0.2625 | 0.4145 | 0.0 | 0.3867 | 0.45 | 0.45 | 0.0 | 0.1 |
| text_tfidf | 0.4364 | 0.6406 | 0.0873 | 0.0641 | 0.2552 | 0.3985 | 0.0 | 0.3867 | 0.45 | 0.45 | 0.0 | 0.1 |
| popular_baseline | 0.1342 | 0.2229 | 0.0268 | 0.0223 | 0.0895 | 0.0071 | 0.0 | 0.3867 | 0.45 | 0.45 | 0.0 | 0.1 |

## Model Notes

- `popular_baseline`: category/region-aware popularity in train.
- `text_tfidf`: retrieval of similar purchases by lexical overlap.
- `text_bm25`: retrieval with BM25 weighting for long procurement texts.
- `collaborative_nmf`: buyer-supplier matrix factorization.
- `hybrid`: tuned as 0.45 BM25 + 0.10 TF-IDF + 0.45 collaborative + 0.00 popularity; repeated suppliers are allowed because recurring procurement is a valid signal.
- tuned hybrid validation: Recall@10=0.7328, MAP@10=0.3431, Coverage@10=0.2764.
