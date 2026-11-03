# Project Overview

## Aim
Design and evaluate a compact, local-first RAG baseline and study the trade-offs involved in running retrieval and answer extraction with constrained resources.

## Problem
Conventional RAG can depend on remote services and large models, introducing network latency, inference costs, privacy concerns and hardware requirements that may be unsuitable for edge scenarios.

## Objectives
1. Load and preprocess local documents.
2. Split documents into overlapping chunks.
3. Generate compact semantic embeddings.
4. Store and retrieve vectors locally using FAISS.
5. Produce transparent extractive answers from retrieved context.
6. Measure indexing time, query latency, chunk count and vector-index size.
7. Document limitations and a path toward actual edge-device experiments.

## Scope
A CPU-capable prototype supporting local text files and News Category JSON Lines records. Desktop results must not be presented as edge-device validation.

## Research questions
- How do chunk size and overlap affect retrieval?
- What latency and storage overhead does a compact embedding model introduce?
- How does top-k affect retrieved context?
- What are the strengths and limitations of extractive answers?
- Which measurements are required before claiming edge suitability?
