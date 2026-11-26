# Workshop Planning Chatbot for BUND Leipzig

> **TL;DR** — Third Year Project (BSc Computer Science, Lancaster University Leipzig). A fully offline retrieval-augmented chatbot built for BUND Leipzig (environmental NGO). It ingests the organisation's existing workshop documents (PDF, DOCX, ODT, XLSX), chunks and embeds them with `bge-m3` into a FAISS index, and generates new structured workshop plans in German with Qwen2.5-7B via Ollama or vLLM. Includes an evaluation harness comparing three generation modes on latency and on grounding against the source corpus, plus vLLM serving variants (chunked prefill, speculative decoding).
>
> **Stack:** Python · FAISS · Ollama · vLLM · OpenAI-compatible API · local GPU (RTX 5070)

This chatbot automates workshop planning. Give it your existing workshop documents, it extracts information from them, and it will use them to create a new workshop plan completely offline.

---

## Contents

1. [Before you start](#before-you-start)
2. [Setting things up](#setting-things-up)
3. [Adding your documents](#adding-your-documents)
4. [Building the search index](#building-the-search-index)
5. [Using the chatbot](#using-the-chatbot)
6. [Appendix: Evaluation and vLLM](#appendix-evaluation-and-vllm)

---

## Before you start

You need two things installed on your computer:

### Python (version 3.10 or newer)

Download it from [python.org](https://www.python.org/downloads/). When installing on Windows, make sure to check **"Add Python to PATH"**.

To check it worked, open a terminal and type:

```bash
python --version
```

You should see something like `Python 3.10.14` or higher.

### Ollama

Ollama is what runs the AI models on your machine.

1. Download it from [ollama.com/download](https://ollama.com/download).
2. Install it and make sure it's open and running.
3. Open a terminal and download the models the chatbot needs.

First, the search model (~1.2 GB):

```bash
ollama pull bge-m3
```

Then, the generation model. Pick one based on how much GPU memory (VRAM) your machine has. The VRAM column shows roughly how much is needed in total during use (model + search model + working memory):

| Model               | VRAM needed | Download size | Command |
|---------------------|------------|---------------|---------|
| Q3 (smallest)       | ~7 GB | ~3.6 GB | `ollama pull qwen2.5:7b-instruct-q3_K_M` |
| Q4 (default)        | ~8 GB | ~4.7 GB | `ollama pull qwen2.5:7b-instruct` |
| Q5 (better quality) | ~9 GB | ~5.5 GB | `ollama pull qwen2.5:7b-instruct-q5_K_M` |
| Q8 (best quality)   | ~12 GB | ~8.1 GB | `ollama pull qwen2.5:7b-instruct-q8_0` |

If you're not sure, start with Q4. If it's too slow or runs out of memory, try Q3. If you have a powerful GPU, Q8 gives the best output quality.

If you chose anything other than the default Q4, open the file `src/config.py` and find this section near the top:

```
# "qwen2.5:7b-instruct"
# "qwen2.5:7b-instruct-q3_K_M"
# "qwen2.5:7b-instruct-q5_K_M"
# "qwen2.5:7b-instruct-q8_0"
```

Then change the default model name on this line:

```
"qwen2.5:7b-instruct" if BACKEND == "ollama" else ...
```

Replace `qwen2.5:7b-instruct` with whichever model you downloaded, e.g. `qwen2.5:7b-instruct-q3_K_M`.

To check your models are installed:

```bash
ollama list
```

You should see both names in the list.

---

## Setting things up

Save the project folder.

Open a terminal inside that folder and run these commands one by one:

**Create a virtual environment:**
```bash
python -m venv venv
```

**Activate it:**

On Windows (PowerShell):
```powershell
.\venv\Scripts\Activate
```

On Windows (CMD):
```powershell
venv\Scripts\activate.bat
```

You should see `(venv)` appear at the start of your terminal line.

**Install the dependencies:**

If your machine has no dedicated GPU, install the CPU-only version of PyTorch first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

This takes a few minutes. Once it finishes without errors, you're ready.

---

## Adding your documents

Put your workshop files into the `data/` folder inside the project:

```
TYP_v2.1/
  data/
    workshop1.pdf
    workshop2.docx
    planning_template.xlsx
    notes.odt
    ...
```

The system can read: `.pdf`, `.docx`, `.odt`, `.xlsx`, `.ods`, `.txt`, `.md`. It also looks inside subfolders.

Then run:

```bash
python -m src.setup.data_prep
```

This reads every document, pulls out the text (including tables), and chops it into smaller pieces the chatbot can search through. You'll see something like:

```
Processing 47 files...
workshop1.pdf: 12 chunks
workshop2.docx: 8 chunks
...
Saved 342 chunks to out/chunks.json
```

---

## Building the search index

Next, turn those text pieces into a searchable index:

```bash
python -m src.setup.embed_index
```

This can take a few minutes. When it's done:

```
Embedding 342 chunks with bge-m3...
Saved index to out/vectors.faiss in 45.23s
Kept 342 / 342 chunks. Bad: 0.
```

You only need to do this once. If you later add, remove, or change documents in `data/`, run both `data_prep` and `embed_index` again.

---

## Using the chatbot

Make sure Ollama is running, then start the chatbot:

```bash
python -m src.cli
```

You'll see:

```
Ready. Type 'exit' to quit.
Mode: cd
```

Type a workshop planning question in German:

```
>: Erstelle einen Workshop zum Thema Klimawandel für 90 Minuten
```

The chatbot finds relevant content from your documents and generates a ZIM table. Type `exit` when you're done.

## Appendix: Evaluation and vLLM

### Evaluation runner

Runs all three generation modes (FRI, CD, NLTF) across a prompt set with timing and quality metrics. Prompts go in a `.txt` file (one per line) or `.jsonl` with `{"id": "1", "prompt": "..."}`.

```bash
python -m src.eval.eval_runner \
  --prompts prompts/prompts_short_german.txt \
  --modes fri cd nltf \
  --repeats 10 --warmup 5 \
  --tag baseline_10_repeats \
  --progress_lines
```

Outputs to `out/eval/`: `*_latency.csv`, `*_answers.jsonl`, `*_meta.json`.

Grounding verification against source corpus:

```bash
python -m src.verify_all --folder out/eval/
```

### vLLM backend

Requires Linux or WSL2. Start the server in a separate terminal:

```bash
source ~/vllm-env/bin/activate
```

```bash
# Baseline
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --port 8000 --dtype auto --gpu-memory-utilization 0.85 --max-model-len 8192
```

```bash
# Chunked prefill variant
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --port 8000 --dtype half --gpu-memory-utilization 0.85 --max-model-len 8192 \
  --enable-chunked-prefill
```

```bash
# Speculative decoding variant
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --port 8000 --dtype auto --gpu-memory-utilization 0.85 --max-model-len 8192 \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 5, "prompt_lookup_num_tokens": 5}'
```

Then on the client side:

```powershell
$env:BACKEND="vllm"
python -m src.eval.eval_runner --prompts prompts/prompts_short_german.txt --modes fri cd nltf --repeats 10 --warmup 5 --tag vllm_baseline --progress_lines
```

### Environment variables

| Variable | Default | What it does |
|----------|---------|-------------|
| `BACKEND` | `ollama` | `ollama` or `vllm` |
| `GENERATOR_MODEL` | `qwen2.5:7b-instruct` | Model name (auto-switches per backend) |
| `ZIM_ROWS` | `7` | Rows in the generated table |
| `NLTF_MAX_REPAIRS` | `2` | Max JSON repair attempts in NLTF mode |
| `VLLM_BASE_URL` | `http://localhost:8000/v1` | vLLM server address |