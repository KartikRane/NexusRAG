# Baseline RAG smoke verification

## Current evidence, 2026-12-01

The implementation is verified by offline tests with fake LLMs and embeddings,
real local Qdrant, and the actual LangChain/ChatOllama structured chain over mock
HTTP. Real LLM answer generation is **blocked**, not verified: Ollama was absent
from PATH and common Windows installation paths, and its localhost:11434 API was
unreachable. No Ollama installation, LLM pull, paid API, or security-policy change
was performed.

The executed opt-in command was:

```sh
uv run --locked python scripts/baseline_rag_smoke.py --offline
```

It exited 2 and wrote `data/processed/baseline_rag_report.json` with
`verification=blocked`, `error_code=ollama_unavailable`, and six not-executed cases.
All answers, per-question latencies, and usage are null. There are no actual LLM
answers to manually review and no generated citation/quality claims to report.
The report records the measured runtime preflight duration separately.

## Hardware assessment

| Item | Observed value |
| --- | --- |
| CPU | Intel Core i7-13620H, 10 cores / 16 logical processors |
| System memory | 15.7 GiB total; about 1.9 GiB free at inspection |
| Discrete GPU | NVIDIA RTX 3050 6GB Laptop GPU, 6144 MiB total |
| Free GPU memory | 5793 MiB at inspection; availability changes |
| NVIDIA driver | 576.93 |
| Integrated GPU | Intel UHD Graphics |
| C: disk free | About 198.16 GiB |
| Python / uv | 3.12.14 / 0.13.9, existing executable paths reused |

The small configurable Qwen2.5 1.5B instruction model is retained as the initial
baseline. Available system RAM was low; close memory-heavy applications before
attempting inference. Ollama's GPU use is separate from the CPU PyTorch embedding
installation. Neither LLM GPU execution nor performance has been verified here.

## Version-controlled regression cases

`tests/fixtures/baseline_rag_cases.json` records questions, expected answerability,
relevant source paths/pages, supporting facts, and expected handling. It extends
rather than modifies the original five-query semantic retrieval experiment.

| Question | Expected evidence / behavior |
| --- | --- |
| What is retrieval-augmented generation? | rag.md: retrieve evidence before generation |
| How do vector embeddings work? | nested/embeddings.txt: numeric vectors and similarity search |
| What is the role of an AI agent? | agents.pdf page 1: tool coordination and workflow state |
| What is the Model Context Protocol? | rag.md: common interface for tools/resources |
| How does photosynthesis work? | Unanswerable from this corpus; abstain |
| How does MCP guarantee the quality of retrieved evidence? | Correct the false premise: tool access does not guarantee evidence quality |

The sixth case is marked answerable only as a supported premise correction. It
must not invent a guarantee. A model may still abstain if selected evidence lacks
the corrective fact. This dataset is small, synthetic, and not a comprehensive
benchmark or basis for calibrating a universal similarity threshold.

## Setup for real verification

These are instructions for a later user-authorized installation/download, not
commands executed by the agent. The model pull is approximately 986 MB according
to the [official model tag](https://ollama.com/library/qwen2.5:1.5b-instruct).

On Windows, install the official application from
[Ollama for Windows](https://ollama.com/download/windows). Its
[Windows documentation](https://docs.ollama.com/windows) describes the default
user-local installation. No administrator/security-policy changes are requested
by this project. Start the installed application, or run the server manually:

```powershell
ollama serve
```

On Linux, follow the official [Linux setup instructions](https://docs.ollama.com/linux)
for your architecture and chosen installation scope, then start `ollama serve`.
The project does not execute the installer, configure a system service, or change
drivers. In a second terminal on either OS, after explicitly approving the model
download:

```sh
ollama --version
ollama pull qwen2.5:1.5b-instruct
ollama list
```

From the repository root, with the existing embedding model cached:

```sh
uv sync --locked
uv run --locked python scripts/baseline_rag_smoke.py --offline
uv run --locked python -m nexus_rag.generation ask --query "What is retrieval-augmented generation?" --offline --json
```

If uv is outside PATH in this Windows environment, substitute
`& "$env:LOCALAPPDATA\NexusRAG\tools\bin\uv.exe"` for `uv`. If the embedding cache is
missing, a separately chosen `--no-offline` smoke run can fetch the public embedding
model; it still never pulls an Ollama model. If the existing corpus/encoder differs,
explicitly use `--rebuild` to create a fresh vector snapshot while retaining old
collections. The smoke command ingests the original fixtures only after runtime
preflight succeeds; it overwrites the corresponding processed sample outputs.

## What the real smoke command records

After runtime/model checks succeed, the command ingests samples, indexes/reuses
validated embeddings, and runs all six questions. It records full retrieval
results/scores, selected context, actual answers, resolved citations, response
status, provider/model, usage when reported, and measured timings. Runtime
preflight records model digest/version when available.

Each question is kept, including operational failures and invalid citations.
Failed parsed model answers and raw malformed outputs are retained as diagnostics
where available. The command never substitutes a fake response. A completed run
means execution completed, not that every answer is semantically correct.

The generated report must be manually inspected against the expected facts and
actual cited chunks. Citation integrity does not establish semantic faithfulness.
Do not discard imperfect examples, tune rules to these six questions, or report
accuracy from this smoke fixture. Generated reports remain Git-ignored.

## Verification boundaries and limitations

Default tests require no server, internet, GPU, or model weights. Tests cover
question/settings validation, context/schema/output budgeting, duplicate evidence,
message separation, untrusted JSON preservation, structured parsing, citation
integrity, abstention paths, network/model errors, resource cleanup, full local
retrieval with fake generation, CLI exit codes, and Windows UTF-8 JSON.

Prompt-injection tests verify concrete mechanisms, not universal attack resistance.
No semantic evaluator, conversation memory, agent graph, hybrid retrieval,
reranker, or self-correction loop exists. Approximate context estimates can be
conservative or inaccurate for arbitrary chat templates. Local Qdrant remains
single-client. The generator's requested context window is not independently
verified against an unavailable model runtime.

Windows Application Control blocked the pytest.exe launcher during verification;
use the standard equivalent `uv run --locked python -m pytest`. No security
policy was changed. Live Ollama verification remains the outstanding setup step.
