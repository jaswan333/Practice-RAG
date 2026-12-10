# Practice RAG App (`practice.py`)

A minimal local Retrieval-Augmented Generation (RAG) CLI script built with Python and [Ollama](https://ollama.com/) that answers questions about **Jaswan** using `personal-facts.txt`.

## How It Works

1. **Load Dataset:** Reads all 150 lines from `personal-facts.txt` (UTF-8).
2. **Embed & Index:** Generates embeddings for each line using `hf.co/CompendiumLabs/bge-base-en-v1.5-gguf` and stores them in an in-memory `VECTOR_DB`.
3. **Retrieve:** Embeds your query and uses cosine similarity to fetch the top 3 most relevant facts (`top_k=3`).
4. **Generate:** Injects the retrieved facts as context into `mistral:7b` via `ollama.chat(..., stream=True)` and streams the answer to the terminal.

## Prerequisites

- Python 3.11+
- Ollama installed and running (`ollama serve` or the Ollama desktop app)
- Required models pulled locally:
  ```bash
  ollama pull mistral:7b
  ollama pull hf.co/CompendiumLabs/bge-base-en-v1.5-gguf
  ```
- Install Python dependency:
  ```bash
  pip install ollama
  ```

## Usage

Run from `d:\Samples\Tech_training`:

```bash
python Ollama_mini_app/practice.py
```

Or from inside `d:\Samples\Tech_training\Ollama_mini_app`:

```bash
python practice.py
```

When prompted (`Whats Your Query about Jaswan?`), try asking:
- `What is Jaswan's favorite local chat model?`
- `What sports or games does Jaswan enjoy?`
- `What is Jaswan's dream travel destination?`
