# One-Page Student Progress Summary (LM Project)

**Technical detail:** see [../CONTRIBUTING.md](../CONTRIBUTING.md) (pipeline, stored preprocessing, training/eval tooling).

I completed and supported the following contributions during the project timeline.

## 1) Core Setup and Environment

- I set up Git and cloned the repository.
- I installed Poetry and verified the software runs.
- I completed VPN and SSH setup and connected to the lab PC.
- I completed communication setup through Discord.

## 2) Presentation and Implementation Contributions

- I presented **API and generation (excluding decoding)** with an implementation overview and test status.
- I contributed to **data loading and model training** implementation and progress tracking.
- I contributed to **datasets and preprocessing** implementation work and reporting.

## 3) Datasets and Streaming Pipeline Contributions

- I implemented and supported storing preprocessed datasets in dataset child classes.
- I added dataset-specific preprocessing and chunk-based storage (paragraph-level with minimum-length constraints).
- I improved storage format toward one paragraph per line and paragraph-length requirements.
- I worked on preprocessing Wikipedia and Gutenberg data, including sentence-boundary splitting fixes.
- I supported FineWiki integration planning and large-dataset loading in chunks.
- I contributed to transitioning dataset child classes toward `torch.Dataset` compatibility.
- I contributed to moving toward a Streaming Dataset-first approach.
- I worked on streaming output as training pairs `(prefix, target)` and supported truncation/padding parameter flow.

## 4) Training and Evaluation Contributions

- I ran model training routines and supported tokenizer/model training workflows.
- I carried out perplexity experiments across n-gram order, context window, hidden size, and dataset size.
- I compared perplexity on training-data subsets versus separate test datasets.

## 5) Team Integration and Project Progress

- I helped integrate and align code across modules.
- I supported merge-readiness efforts for combining individual contributions into the main branch.

## Timeline Highlights

- Week 44 onward: presentations plus API/generation and training support.
- Weeks 46-51 and Weeks 2-6: preprocessing/storage, streaming migration, and chunk-based large-data handling.
- Weeks 10-12: large-scale training support and perplexity experiments.

This document is prepared for direct professor submission as a concise record of my implementation, support, and experimental contributions.
