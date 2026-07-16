# Cricket GPT

This project is a simple Ollama-based cricket RAG app.

## Setup

1. Install `uv`.
2. Create a virtual environment:

   `py -3.13 -m uv venv --seed .venv`

3. Install dependencies:

   `py -3.13 -m uv pip install --python .venv -e .`

4. Start Ollama locally.
5. Pull a model if needed:

   `ollama pull llama3.2`
   `ollama pull nomic-embed-text`

6. Run the app:

   `.venv\Scripts\streamlit.exe run app.py`
