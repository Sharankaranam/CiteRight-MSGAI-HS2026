# MSGAI-HS2026

Project repository for the course MSGAI (HS 2026).

## CiteRight: checking the citations of a scientific RAG system

CiteRight answers questions about scientific papers with a small open model, then checks every cited sentence with a fine-tuned
citation verifier. Sentences that their cited passage does not support are removed; if nothing is left, the system answers
*"Not enough evidence."*

- **Start here:** [`citeright/README.md`](citeright/README.md) (method, setup, results, limitations)
- **Try the demo:** [`citeright/demo/README.md`](citeright/demo/README.md)
- **Notebooks:** [`citeright/notebooks/`](citeright/notebooks/), in order from 1 to 8
