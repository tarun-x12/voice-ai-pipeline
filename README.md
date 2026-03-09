# Voice AI Evaluation Pipeline

An automated, locally-hosted evaluation framework for Voice AI systems. This pipeline ingests audio recordings, transcribes them using Faster-Whisper, and evaluates the output against ground-truth text using deterministic LLM grading and mathematical metrics.

## Architecture & Frameworks
**Audio Transcription:** `faster-whisper` (CTranslate2 backend for CPU-optimized inference).
**Word Error Rate (WER):** `jiwer` library for standard substitution/deletion/insertion penalties.
**Semantic Similarity:** `sentence-transformers` (`all-MiniLM-L6-v2`) for high-dimensional cosine similarity.
**Hallucination Detection:** `ollama` (llama3.2) acting as a local LLM judge.

## Determinism Guarantees
Large Language Models are inherently stochastic. To guarantee deterministic scoring across evaluation runs for the Hallucination Metric, the Ollama API is constrained with the following parameters:
1. `temperature = 0.0`: Removes random sampling, forcing the model to pick the most probable token.
2. `seed = 42`: Fixes the RNG state to ensure identical processing paths for identical inputs.
3. Strict System Prompting: Constrains the output to a strict binary (`1` or `0`).

## Setup and Installation
1. Install the Python dependencies:
   pip install -r requirements.txt