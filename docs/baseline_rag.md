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

## Phase 3C runtime recheck and reporting stabilization

The Phase 3C inspection again found no Ollama executable on PATH or in the usual
Windows user/Program Files locations, no Ollama process, and no reachable API at
`http://localhost:11434`. Per the phase instructions, real inference verification
stopped. No runtime was installed, no weights were downloaded, and no Windows
security settings were changed. No standalone inference, structured real-model
response, six-case generation, or manual answer-grounding review was possible.

At this inspection system RAM was 15.7 GiB total with 2.97 GiB free. NVIDIA SMI
reported an RTX 3050 Laptop GPU with 6144 MiB total, 5811 MiB free, 0% utilization,
and driver 576.93. These are inspection snapshots, not evidence that an LLM used
GPU acceleration. The earlier hardware table records the previous observation.

The existing smoke report omitted several requested reproducibility fields. Its
reporting was extended without changing prompts, retrieval, generation, or
citation validation. The refreshed report now records:

- Prompt version, retrieval settings, configured embedding model/revision/device,
  package versions, and the current processed-corpus fingerprint when readable.
- Saved index manifest and embedding revision, explicitly labeled historical and
  **not reverified in this run**. Merely reading a ready manifest is not a fresh
  database/model compatibility verification. Successful indexing marks its own
  verification separately when the runtime is available.
- Explicit error codes, per-case citation-check and manual-grounding-review states,
  and timing statistics derived only from measured attempts. No-call abstentions
  are excluded from generation-attempt timing averages.

For this blocked run all six cases remain `not_executed`; answers and per-question
latencies/usage remain null, citation checks are `not_evaluated`, and grounding
reviews are `not_performed`. There are zero generation attempts and no observed
model-quality conclusions. These reporting paths have offline regression tests.
The original five-query semantic retrieval experiment remains unchanged.

### Specific Windows setup steps (manual, not executed)

1. Download the installer from [Ollama for Windows](https://ollama.com/download/windows)
   and run it using its default per-user installation. The official
   [Windows instructions](https://docs.ollama.com/windows) state administrator
   rights are not required. This step requires the user's installation decision.
2. Open a new PowerShell window so the installer-added PATH is available:

```powershell
Get-Command ollama
ollama --version
Invoke-RestMethod http://localhost:11434/api/version
```

If the desktop application is not already serving the API, run `ollama serve`
in a separate terminal and leave it running. If PATH has not refreshed, the
usual executable is `$env:LOCALAPPDATA\Programs\Ollama\ollama.exe`.

3. After explicitly approving the approximately 986 MB model download:

```powershell
ollama pull qwen2.5:1.5b-instruct
ollama list
ollama run qwen2.5:1.5b-instruct "Reply with READY."
ollama ps
nvidia-smi
```

Inspect loaded-model/runtime information rather than assuming GPU acceleration.
Ollama's own runtime is independent of CPU-only PyTorch embeddings.

4. From the repository root, execute the existing real structured RAG workflow:

```powershell
& "$env:LOCALAPPDATA\NexusRAG\tools\bin\uv.exe" run --locked python scripts/baseline_rag_smoke.py --offline
& "$env:LOCALAPPDATA\NexusRAG\tools\bin\uv.exe" run --locked python -m nexus_rag.generation ask --query "What is retrieval-augmented generation?" --offline --json
```

The smoke command uses ChatOllama's JSON-schema integration and preserves all six
results and failures. Review every actual answer against the cited chunk text,
especially photosynthesis abstention and the MCP guarantee's false premise.
Citation integrity is not semantic faithfulness. Do not start Phase 4 or label
the live baseline verified until these real execution and review steps complete.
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
