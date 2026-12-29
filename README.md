# Edge RAG on an RTX 4060

[![CI](https://github.com/1brah1/RAG_PROTOTYPE/actions/workflows/ci.yml/badge.svg)](https://github.com/1brah1/RAG_PROTOTYPE/actions/workflows/ci.yml)

A small Retrieval-Augmented Generation (RAG) pipeline that answers questions about your PDFs on an 8 GB laptop GPU. Embeddings run on the CPU, so the language model gets the VRAM to itself. One environment variable switches generation between a local Ollama model and NVIDIA's hosted NIM API.

## Architecture

![Edge RAG architecture diagram](image_1.png)

```text
PDF -> chunks -> CPU embeddings -> Chroma -> top-k retrieval -> local or NIM model -> answer + sources
```

Both providers sit behind the same `InferenceClient` interface and return the same fields. You choose one with `INFERENCE_PROVIDER=local` or `INFERENCE_PROVIDER=nim`. There is no automatic failover between them.

## Benchmarks

Measured on 25 April 2026 with an RTX 4060 (8 GB). The corpus is the Jetson Orin NX datasheet, and each of the three questions was asked 10 times per model.

Averages across the three questions:

| Provider | Model | Time to first token (s) | Tokens/s | GPU memory used (MB) | Faithfulness (manual, n=5) |
|---|---|---:|---:|---:|---:|
| local | llama3.1:8b-instruct-q4_K_M | 2.715 | 14.94 | 5305 | 5/5 |
| local | llama3.1:8b-instruct-q8_0 | 3.021 | 5.43 | 7315 | 5/5 |
| nim | meta/llama-3.1-8b-instruct | 0.771 | 33.66 | n/a (runs remotely) | 5/5 |

By question (TTFT is time to first token in seconds, TPS is tokens per second):

| Question | q4 TTFT | q4 TPS | q8 TTFT | q8 TPS | NIM TTFT | NIM TPS |
|---|---:|---:|---:|---:|---:|---:|
| What is the theoretical peak memory bandwidth of Jetson Orin NX? | 3.284 | 5.89 | 3.848 | 3.48 | 0.370 | 28.17 |
| What CPU architecture and core count are listed for Jetson Orin NX? | 2.332 | 16.53 | 2.609 | 6.03 | 0.651 | 35.52 |
| What power modes or power range are specified for Jetson Orin NX? | 2.528 | 22.41 | 2.604 | 6.77 | 1.292 | 37.30 |

### How to read these numbers

- **Tokens/s covers the whole request.** It is output tokens divided by total time, including the wait for the first token, so short answers score lower.
- **Local times probably include about 2 s of connection delay per request.** The default Ollama address was `localhost`, which Windows tries over IPv6 first. On the same laptop, a request to a test server took about 2.02 s through `localhost` and under 0.01 s through `127.0.0.1`. The default is now `127.0.0.1`, but the benchmark hasn't been rerun, so the local results above are probably slower than the model really is.
- **GPU memory is for the whole card.** It is one `nvidia-smi` reading taken after each answer, so it can include other programs and miss short peaks.
- **An earlier version listed 7315 MB for all three models.** That was wrong for two of them. The NIM runs started less than a minute after the q8 runs, while Ollama still had the q8 model loaded, so the reading was that idle model (GPU utilisation was 0% throughout). The q4 figure came from one reading taken before its first answer, which also matched a leftover q8 model. The benchmark now skips GPU readings for NIM and ignores readings taken before generation. The summaries were recalculated from the original runs, and the raw readings are still in the reports.
- **Faithfulness is a small manual check.** It asks whether an answer is supported by the retrieved text, for five answers per model. The sampled answers and scores weren't saved, so you can't check them from this repo.
- **Faithful doesn't mean complete.** For the power question, retrieval returned pages 39, 40 and 42 but missed page 9, which lists the actual power modes. None of the models could give the full list.

Raw reports: [local q4](benchmarks/benchmark_report_local_q4_jetson_multi.json), [local q8](benchmarks/benchmark_report_local_q8_jetson_multi.json), [NIM](benchmarks/benchmark_report_nim_jetson_multi.json) and the [summary](benchmarks/benchmark_summary_jetson_multi.json).

### Run your own

```bash
edge-rag benchmark --query "What is X?" --query "How does Y work?" --output benchmarks/my_report.json
```

Each question runs 10 times unless you pass `--runs`. Add `--compare-q8` to run the q8 model as well. That step is skipped if q4 used more than 7500 MB or the q8 model isn't installed.

The current code also asks the model to grade each answer against the retrieved text and saves the result as `faithfulness_score`. The published reports were made before that was added.

## Install

You need Python 3.10+. To run models locally you also need [Ollama](https://ollama.com/) and an NVIDIA driver with `nvidia-smi`. The benchmarks used an 8 GB GPU.

```bash
git clone https://github.com/1brah1/RAG_PROTOTYPE.git
cd RAG_PROTOTYPE
python -m venv .venv
source .venv/Scripts/activate   # Git Bash on Windows
# .venv\Scripts\Activate.ps1    # PowerShell
# source .venv/bin/activate     # Linux and macOS
pip install -e .
cp .env.example .env
```

With Ollama running, download the q4 model and check your setup:

```bash
edge-rag pull-model
edge-rag preflight
```

The q8 model is optional: `ollama pull llama3.1:8b-instruct-q8_0`.

## Usage

```bash
# Index every PDF in data/pdfs, or just one
edge-rag index
edge-rag index --pdf-path data/pdfs/sample.pdf

# Ask a question
edge-rag ask --query "What does the document say about memory bandwidth?"

# Ask both providers and check that they return the same fields
edge-rag parity --query "Summarize the key constraints."
```

To use NIM, set these in `.env`:

```bash
INFERENCE_PROVIDER=nim
NVIDIA_API_KEY=nvapi-REPLACE_ME
```

Every answer ends with its sources:

```text
Sources:
- filename=<name>, page=<n>, chunk_id=<id>
```

## Docker

The image contains the CLI and CPU embeddings. Ollama stays on the host. With Docker Desktop, run this from Bash:

```bash
docker build -t edge-rag .
docker run --rm -v "$PWD/data:/app/data" -v edge-rag-models:/root/.cache/huggingface edge-rag index
docker run --rm -v "$PWD/data:/app/data" -v edge-rag-models:/root/.cache/huggingface edge-rag ask --query "What is the peak memory bandwidth?"
```

On Linux, add `--add-host=host.docker.internal:host-gateway` and make sure Ollama accepts connections from the container. The container can't see the GPU, so use the normal install for benchmarks.

## Tests

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

The tests don't need a GPU, Ollama or an API key.

## Keeping your API key safe

Keep your key in `.env`, which Git ignores, and only put placeholders in `.env.example`. `edge-rag preflight` scans the project for anything that looks like a real `nvapi-` key, except in hidden files such as `.env`. If a key does leak, revoke it straight away.

## License

The code is under the [MIT License](LICENSE). The Jetson datasheet in `data/pdfs` belongs to NVIDIA and isn't covered by it.
