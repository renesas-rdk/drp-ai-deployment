# DRP-AI Deployment — Technical Architecture

**Version:** 1.0
**Date:** 2026-08-03
**Status:** Draft
**Repository:** https://partnergitlab.renesas.solutions/sst1/industrial/ws078/ai/drp-ai-deployment.git
**Branch:** `feat-support-evaluation-tools`

Diagrams are PlantUML. Render with the PlantUML VS Code extension, `plantuml *.puml`,
or by pasting the code block into https://www.plantuml.com/plantuml.

---

## Table of Contents

- [DRP-AI Deployment — Technical Architecture](#drp-ai-deployment--technical-architecture)
  - [Table of Contents](#table-of-contents)
  - [1. Introduction](#1-introduction)
    - [System Capabilities](#system-capabilities)
    - [Key Technical Decisions](#key-technical-decisions)
  - [2. System Overview](#2-system-overview)
    - [2.1 System Components](#21-system-components)
    - [2.2 System Architecture Diagram](#22-system-architecture-diagram)
  - [3. Host–Board Interface](#3-hostboard-interface)
    - [3.1 Transport](#31-transport)
    - [3.2 Endpoint and Path Assignment](#32-endpoint-and-path-assignment)
    - [3.3 Authentication](#33-authentication)
  - [4. Host Orchestrator Architecture](#4-host-orchestrator-architecture)
    - [4.1 Module Diagram](#41-module-diagram)
    - [4.2 Run Lifecycle](#42-run-lifecycle)
    - [4.3 Configuration Resolution](#43-configuration-resolution)
  - [5. Board Runner Architecture](#5-board-runner-architecture)
    - [5.1 Class Diagram](#51-class-diagram)
    - [5.2 Job Execution Flow](#52-job-execution-flow)
    - [5.3 Measurement Windows](#53-measurement-windows)
  - [6. Model Framework (`drpai`)](#6-model-framework-drpai)
    - [6.1 Class Diagram](#61-class-diagram)
    - [6.2 Adding a New Model](#62-adding-a-new-model)
  - [7. Error Handling and Exit Codes](#7-error-handling-and-exit-codes)
  - [Appendix A. Directory Structure](#appendix-a-directory-structure)
  - [Appendix B. Related Documents](#appendix-b-related-documents)

---

## 1. Introduction

`drp-ai-deployment` is the development and validation toolchain for AI models compiled to
the Renesas RZ/V2H DRP-AI accelerator. It answers two questions about a compiled model:
*does it produce correct results*, and *is it fast and light enough for the target*.

A single command on the Host PC drives the whole flow. It ships code, model artifacts and
images to the board over `rsync`, runs inference there over `ssh`, pulls the results back,
and scores and profiles them locally. The board runs no service and holds no state between
runs.

### System Capabilities

- **Detection mode** — run a compiled model over one or more images and return the
  predictions, latency breakdown and rendered overlays.
- **Evaluation mode** — run a model over a ground-truth dataset and report task-specific
  accuracy: precision/recall/F1, mean IoU and mAP for detection and OBB; EPE, NME and PCK
  for 2D keypoints.
- **Profiling** — latency percentiles, effective FPS, worker and board CPU utilisation,
  and worker and board memory including model-load cost.
- **Multi-model sequencing** — any number of models defined in one settings file, executed
  back to back, with a cross-run comparison table.
- **Single command** — one entry point covers detection, evaluation and profiling.

### Key Technical Decisions

| Decision | Rationale |
| --- | --- |
| File-based transport over `ssh` and `rsync` | The Host PC needs only Python, `ssh` and `rsync`. Connection failures are immediate and diagnosable, transfers are incremental, and every board-side action is a command a developer can reproduce by hand. |
| `embedded_prediction_set.json` is the board↔host contract | Inference is decoupled from scoring. The evaluation and profiling tools consume this file and need no knowledge of how it was produced, and a stored prediction set can be re-scored or re-profiled without a board. |
| One job = one model = one process | Process exit provides OS-level cleanup, so model isolation needs no in-process machinery, and each model's memory baseline is genuinely fresh. |
| Visualization rendering happens strictly after `ResourceProfiler.finalize()` | Overlay rendering allocates. Inside the measurement window it would inflate peak RSS and board memory, making a visualized run incomparable to a plain one. |
| One `models_config.yaml` for all consumers | Every consumer resolves model tuning from the same file, so the demo app and the evaluation flow cannot disagree about a threshold. |
| Settings in JSON, model tuning in YAML | JSON is the machine-facing "what runs" surface, generated and snapshotted per run. YAML holds the model tuning, where the comments explaining each threshold are load-bearing. |

---

## 2. System Overview

The system spans two machines. The **Host PC** owns orchestration, ground truth, scoring
and reporting. The **RZ/V2H-RDK board** owns inference and on-board resource measurement.
Neither machine runs a service: the host initiates every interaction, and the board's
entry point is a batch process that starts, works and exits.

This separation is deliberate. Everything that needs ground truth, metric definitions or
report rendering stays on the host, where it can be changed and tested without a board.
Everything that needs the DRP-AI hardware stays on the board, where it is the only thing
running.

### 2.1 System Components

| Component | Description |
| --- | --- |
| **Host PC** | Ubuntu 24.04 LTS, Python 3.12. Runs `drpai.py`, the `cli/` orchestrator, and the `evaluation/` and `profiling/` tools. Holds the settings file, model tuning YAML, ground-truth datasets and all reports. Requires `ssh` and `rsync`. |
| **RZ/V2H-RDK board** | Python 3.12. Runs `apps/board_runner/run_job.py` on demand over ssh. Requires the MERA and TVM vendor wheels. |
| **DRP-AI IP / MERA runtime** | EdgeCortix MERA (`mera`, `mera2_runtime`) executing the TVM-compiled deployment on the DRP-AI accelerator. Reached through `drpai.runtime.DRPAIRuntime`. |
| **Compiled model artifacts** | Per-model MERA deployment folders (e.g. `mp_handlandmark_fhd_crop`), produced off-line by the TVM toolchain and mirrored to the board by `rsync`. Compilation is out of scope for this tool. See [DRP-AI TVM](https://github.com/renesas-rz/rzv_drp-ai_tvm). |
| **Ground-truth datasets** | `datasets_ground_truth/<name>/` — `dataset_meta.json`, `ground_truth.json` and `images/`. Host-side only; the board never sees ground truth. |

### 2.2 System Architecture Diagram

```plantuml
@startuml system_architecture
title DRP-AI Deployment - System Architecture

skinparam componentStyle rectangle
skinparam shadowing false

package "Host PC (Ubuntu 24.04 LTS)" #E8F0FE {
  [drpai.py] as CLI
  [cli/\nconfig - preflight - remote\njob - pipeline - summary] as CLILIB
  [evaluation/\nmatching - metrics - report] as EVAL
  [profiling/\nlatency - CPU - memory] as PROF
  folder "settings.json\nmodels_config.yaml" as CFG
  folder "datasets_ground_truth/" as GT
  folder "reports/<run>/<mode>/" as REPORTS
}

cloud "LAN\nssh + rsync" as NET #EEEEEE

package "RZ/V2H-RDK Board (Ubuntu 24.04)" #FCE8E6 {
  [apps/board_runner/run_job.py] as RUNJOB
  [InferenceRunner] as IR
  [ResourceProfiler] as RP
  [drpai/\nshared library] as LIB
  folder "<workspace>/.drpai_runs/<run>/" as WORK
}

node "DRP-AI Hardware" #E6F4EA {
  [MERA runtime] as MERA
  [DRP-AI IP] as IPCORE
}

CFG --> CLILIB
GT --> CLILIB
CLI --> CLILIB

CLILIB --> NET : code + model dir\n+ images + job.json
NET --> WORK
WORK --> RUNJOB : job.json
RUNJOB --> IR
RUNJOB --> RP
IR --> LIB
LIB --> MERA
MERA --> IPCORE
RUNJOB --> WORK : embedded_prediction_set.json\n+ visualizations
WORK --> NET : results
NET --> REPORTS

REPORTS --> EVAL
EVAL --> REPORTS : evaluation_summary.md/json/csv
REPORTS --> PROF
PROF --> REPORTS : profiling_report.md\nprofiling_visualization.html

@enduml
```

*Figure 1. System components and data flow*

The architecture diagram shows:

- **Two machines, one initiator.** Every arrow crossing the LAN boundary originates on the
  Host PC. The board exposes no listening port and holds no state between runs.
- **A single board entry point.** Both detection and evaluation mode invoke `run_job.py`;
  the difference is whether ground truth exists on the host to score against.
  `demo_app.py` provides manual on-board debugging and is not part of the orchestrated
  flow.
- **The report directory is the join point.** The board writes
  `embedded_prediction_set.json`; `evaluation/` and `profiling/` read it. Neither knows how
  it arrived.
- **Ground truth never leaves the host.** The board receives images and a label map, not
  annotations, so it cannot influence its own score.

---

## 3. Host–Board Interface

### 3.1 Transport

The host reaches the board with two standard tools:

- **`rsync`** for bulk transfer — repository code, the compiled model folder, and input
  images.
- **`ssh`** for a single non-interactive command invocation per run.

The transport rests on these properties:

- **Direct addressing.** An ssh endpoint either responds or fails immediately with a
  specific error, so connectivity problems are diagnosed rather than waited out.
- **No host-side runtime dependency.** The Host PC needs Python, `ssh` and `rsync`, all
  present by default on Ubuntu 24.04.
- **Incremental by construction.** `rsync` skips unchanged content, so repeated runs
  transfer only the delta. Model deployment folders are the bulk of the payload and rarely
  change between runs.
- **Debuggable by hand.** Every board-side action is a command a developer can paste into
  a terminal, with the same inputs on disk.
- **Bounded blast radius.** `--delete` is applied only to the mirrored code and model
  directories, never to the workspace root, so board-side outputs and unrelated files are
  never removed.

### 3.2 Endpoint and Path Assignment

| Device | Address | Assignment | Rationale |
| --- | --- | --- | --- |
| Host PC | any | — | Initiates all traffic; needs no fixed address. |
| RZ/V2H-RDK board | `board.host` in `settings.json` | Static or DNS name | The host must address the board explicitly. |

Remote layout under `board.workspace` (required in `settings.json`):

```text
<workspace>/                              e.g. /home/ubuntu/drpai_ws
├── drp-ai-deployment/                    rsync mirror of the repository  (--delete)
├── <model_dir>/                          rsync mirror per model, e.g.    (--delete)
│                                         mp_handlandmark_fhd_crop/
└── .drpai_runs/                          tool-owned, created and cleaned by the tool
    └── <run_name>/
        ├── job.json                      job manifest, host-generated
        ├── inputs/                       staged images
        └── out/                          embedded_prediction_set.json,
                                          visualizations/, stderr
```

`.drpai_runs/` sits outside every `--delete` mirror: outputs written by the board must
survive the next sync. A single `workspace` key is sufficient because the work directory is
derived from it rather than configured separately.

### 3.3 Authentication

Three modes, in precedence order:

| Setting | Behaviour | Notes |
| --- | --- | --- |
| `board.ssh_key` | Path to a private key, passed to `ssh -i` and `rsync -e`. | Recommended. Works natively with both tools. |
| `board.password_env` | Name of an environment variable holding the password. Requires `sshpass`. | The variable name is stored, never the password. Neither `ssh` nor `rsync` accepts a password on stdin. |
| neither | Plain `ssh` — agent, default key, or a passwordless account. | Default for boards already configured for key-based login. |

A literal password field is intentionally not part of the schema: a settings file lives in
a git repository, and a credential committed once tends to outlive the reason it was added.

---

## 4. Host Orchestrator Architecture

### 4.1 Module Diagram

`drpai.py` performs argument parsing only and delegates immediately; all logic lives in
`cli/` so it can be tested without a board.

```plantuml
@startuml host_module_diagram
title Host Orchestrator - Module Diagram

skinparam componentStyle rectangle
skinparam shadowing false

[drpai.py] as MAIN

package "cli/" {
  [config.py] as CONF
  [preflight.py] as PRE
  [job.py] as JOB
  [remote.py] as REMOTE
  [pipeline.py] as PIPE
  [summary.py] as SUM
}

package "evaluation / profiling" {
  [evaluate_prediction_set()] as EVALFN
  [build_profile_report()] as PROFFN
}

MAIN --> CONF : parsed argv
CONF --> PIPE : RunSpec[]
PIPE --> PRE
PIPE --> JOB
PIPE --> REMOTE
PIPE --> EVALFN
PIPE --> PROFFN
PIPE --> SUM

JOB ..> REMOTE : staged inputs
PRE ..> CONF : validated

@enduml
```

*Figure 2. Host orchestrator modules*

| Module | Responsibility | Explicitly does not |
| --- | --- | --- |
| `drpai.py` | `argparse` definition; hand a namespace to `cli/`. | Contain logic. |
| `cli/config.py` | Parse and validate `settings.json`; merge CLI → run → defaults → built-in into a `RunSpec` per selected run. | Touch the network or the filesystem beyond reading config. |
| `cli/preflight.py` | Every failure detectable before the board is contacted. | Mutate anything. |
| `cli/job.py` | Build `job.json`; stage images into the remote work directory. | Interpret results. |
| `cli/remote.py` | `ssh` and `rsync` invocation, authentication, exit-code propagation, stderr capture. | Know anything about models or metrics. |
| `cli/pipeline.py` | Mode dispatch, the per-run loop, `--keep-going`, report assembly, `run_meta.json`. | Shell out directly. |
| `cli/summary.py` | Cross-run comparison table at `reports/summary.md`. | Recompute metrics. |

Evaluation and profiling are invoked **in-process** as function calls, not as subprocesses.
Tracebacks stay intact and no argument string has to be constructed and re-parsed.

### 4.2 Run Lifecycle

One selected run proceeds through the following steps. Steps 6 and 7 are skipped in
detection mode; step 7 is additionally skipped when `profiling` is `false`.

| Step | Stage | Description | On failure |
| --- | --- | --- | --- |
| 1 | Load | Parse `settings.json`, apply precedence, build `RunSpec[]`. | Exit 1 |
| 2 | Preflight | Validate everything checkable without the board (see below). | Exit 1 |
| 3 | Sync | `rsync` repository → `<workspace>/drp-ai-deployment/`; model folder → `<workspace>/<basename>/`; write `job.json` and staged images → `<workspace>/.drpai_runs/<run>/`. | Exit 2 |
| 4 | Execute | One `ssh` invocation: `cd <workspace>/drp-ai-deployment && [. <venv>/bin/activate &&] [DEBUG=1] python3 -m apps.board_runner.run_job --job ... --out ...` | Exit 3 |
| 5 | Fetch | `rsync` `<workspace>/.drpai_runs/<run>/out/` → `reports/<run>/<mode>/`. | Exit 2 |
| 6 | Evaluate | `evaluate_prediction_set()` in-process → `evaluation_summary.md` (+ `.json`, `.csv`). | Exit 4 |
| 7 | Profile | `build_profile_report()` in-process → `profiling_report.md` (+ HTML). | Exit 4 |
| 8 | Record | Write `run_meta.json`: git SHA, board identity, model checksum, timestamps, resolved settings snapshot. | Exit 4 |
| 9 | Summarise | After the last run, write `reports/summary.md`. | Exit 4 |

With `--keep-going`, a failing run is recorded and the loop continues to the next; the
process exits 5 if any run failed.

**Preflight checks (step 2)** — all before any board contact, because a multi-model
sequence is long enough that failing on the fourth run for a typo is expensive:

- `run.name` is a single path component. The profiling tool rejects names containing a
  path separator, so a name with a slash would fail only after the board work completed.
- `model_path`, `dataset` and every `image` exist on the host.
- `model_key`, when present, resolves in `models_config.yaml`.
- `dataset_meta.target_model.model_name` matches `run.model`.
- Every image filename stem equals its `sample_id` in `ground_truth.json`. Prediction-to-
  sample matching depends on this; see §5.2.
- The board is reachable and `workspace` is writable.

### 4.3 Configuration Resolution

Every effective value is resolved from four sources, highest precedence first:

| Precedence | Source | Scope |
| --- | --- | --- |
| 1 | CLI flag | Run overrides require `--run` to select exactly one entry. Evaluation overrides apply to all selected runs and require a mode including evaluation. |
| 2 | `runs[i]` | Per-model settings and overrides. |
| 3 | `defaults` | Shared across all runs. Prevents the same thresholds being restated per model, where they drift. |
| 4 | Tool built-in | The dataclass and `argparse` defaults in `evaluation/` and `profiling/`. |

The resolved values — not the source file — are written to `reports/<run>/<mode>/run_meta.json`,
so a report always records the settings that actually produced it.

---

## 5. Board Runner Architecture

### 5.1 Class Diagram

```plantuml
@startuml board_runner_classes
title Board Runner - Class Diagram

skinparam shadowing false

class RunJob {
  - job : dict
  - out_dir : Path
  + main(job_path, out_dir)
  - _load_job()
  - _run_images()
  - _render_visualizations()
  - _write_prediction_set()
}

class InferenceRunner {
  + model : BaseModel
  + label_map : dict[int, str]
  + resource_profiler : ResourceProfiler
  + run(image_path, prediction_id) : TimedInferenceResult
  + close()
}

class ResourceProfiler {
  - _board_cpu_count : int
  - _worker_baseline_rss_mib : float
  - _sampler : BoardMemorySampler
  + begin_sample(prediction_id)
  + end_sample(sample)
  + mark_model_loaded()
  + finalize() : dict
  + close()
}

class BoardMemorySampler {
  + interval_sec : float
  + baseline_mib : float
  + peak_mib : float
  + start()
  + sample() : float
  + stop() : float
}

class TimedInferenceResult {
  + result : Detections | OBBDetections | Keypoints
  + latency_ms : dict[str, float]
  + image_rgb : ndarray
}

abstract class BaseModel {
  + preprocess(input_data)
  + inference(model_input)
  + {abstract} postprocess(model_output)
}

RunJob o-- InferenceRunner
RunJob o-- ResourceProfiler
InferenceRunner --> ResourceProfiler : begin/end sample
InferenceRunner --> BaseModel : preprocess/inference/postprocess
InferenceRunner --> TimedInferenceResult : returns
ResourceProfiler o-- BoardMemorySampler

@enduml
```

*Figure 3. Board runner classes*

### 5.2 Job Execution Flow

```plantuml
@startuml board_job_flow
title Board Runner - Job Execution Flow

skinparam shadowing false

start
:Read job.json;
:ResourceProfiler()\nbaseline worker RSS,\nstart board memory sampler (10 ms);
:InferenceRunner(model, model_path,\nmodel_key, models_config, label_map);
note right: One model per job.\nProcess exit provides cleanup.
:profiler.mark_model_loaded();

partition "Measurement window" {
  repeat
    :begin_sample(prediction_id);
    :preprocess -> inference -> postprocess;
    :end_sample(sample);
    :buffer (result, image_rgb);
  repeat while (more images?) is (yes)
  ->no;
  :profiling = profiler.finalize();
}

if (visualize?) then (yes)
  :draw_result() + write JPEG\nfor each buffered result;
  note right: Strictly after finalize()\nso rendering cannot inflate\npeak memory.
else (no)
endif

:Write embedded_prediction_set.json\n(schema drpai_embedded_prediction);
stop
@enduml
```

*Figure 4. Board job execution flow*

The flow diagram shows:

- **One model load per job.** The model is constructed once and reused across every image,
  so per-image latency excludes load cost and `mark_model_loaded()` captures that cost
  separately.
- **Results are buffered, not rendered inline.** Rendering is deferred until after the
  measurement window closes; see §5.3.
- **`image_path` is echoed verbatim.** Each entry carries the `source_path` supplied in
  `job.json`, not the staged board-side path. Host-side matching resolves a prediction to
  a ground-truth sample by the basename stem of this value, so rewriting it would push
  every prediction onto the heuristic fallback path.
- **No warmup handling on the board.** All images are executed and recorded; the host
  excludes the first *N* samples from the profiling aggregates while keeping them visible
  in the per-sample table.

### 5.3 Measurement Windows

Profiling figures are the product of this tool, so what falls inside each measurement
window is an architectural constraint rather than an implementation detail.

| Window | Opens | Closes | Includes | Excludes |
| --- | --- | --- | --- | --- |
| **Latency** (per image) | `begin_sample()` | `end_sample()` | preprocess, inference, postprocess | image load from disk, model load, rendering, all I/O |
| **CPU** (per image) | `begin_sample()` | `end_sample()` | worker CPU seconds (`getrusage`, single-core-equivalent); board busy fraction (`/proc/stat` delta, all cores) | everything outside the per-image window |
| **Memory** (per session) | `ResourceProfiler()` | `finalize()` | model load, all inference, the sampler's 10 ms peak tracking of `MemTotal − MemAvailable` | visualization rendering, prediction-set serialisation |

Two consequences follow:

1. **Rendering must happen after `finalize()`.** Overlay drawing allocates image buffers;
   inside the memory window a visualized run would report a higher peak than an identical
   plain run, and the two would no longer be comparable.
2. **Memory figures deliberately include model load.** `worker_after_model_load_rss` and
   `board_after_model_load_used` are recorded separately, so load cost and steady-state
   cost can be read apart without a second measurement mode.

---

## 6. Model Framework (`drpai`)

`drpai` is the shared library used by both the board runner and the demo app. It provides
the model abstraction, the DRP-AI runtime wrapper, the model registry, the result types,
and the overlay renderer in `drpai/visualize.py`.

### 6.1 Class Diagram

```plantuml
@startuml drpai_classes
title drpai Shared Library - Class Diagram

skinparam shadowing false

abstract class BaseModel {
  + preprocessor
  + postprocessor
  + runtime
  + model_metadata
  + label_map
  + load(model_path, device, start_address, frequency_index, target)
  + run(input_data)
  + preprocess(input_data)
  + inference(model_input)
  + {abstract} postprocess(model_output)
  + close()
  + get_shape_info()
}

class DRPAIRuntime {
  - model_path
  - device
  - start_address
  - frequency_index
  + infer(data)
  + close()
}

class ModelRegistry {
  + {static} register_model(name, model_cls, ...)
  + {static} create(name, config, post_config, ...)
  + {static} create_with_runtime(name, model_path, ...)
  + {static} list_models()
}

package "models/" {
  class HRNetV2Model
  class MediaPipeHandLandmarkModel
  class YOLOv8Model
  class YOLOv8OBBModel
  class YOLOXModel
}

package "types" {
  class Detections
  class OBBDetections
  class Keypoints
}

BaseModel <|-- HRNetV2Model
BaseModel <|-- MediaPipeHandLandmarkModel
BaseModel <|-- YOLOv8Model
BaseModel <|-- YOLOv8OBBModel
BaseModel <|-- YOLOXModel

BaseModel o-- DRPAIRuntime : runtime
ModelRegistry --> BaseModel : creates

YOLOv8Model ..> Detections
YOLOXModel ..> Detections
YOLOv8OBBModel ..> OBBDetections
HRNetV2Model ..> Keypoints
MediaPipeHandLandmarkModel ..> Keypoints

@enduml
```

*Figure 5. `drpai` shared library*

Each model owns two dataclass configs — a preprocess config and a postprocess config —
whose fields are the override surface exposed through `models_config.yaml`. An override key
that does not exist on the dataclass is rejected at load time with the valid key list, so a
typo fails loudly rather than being silently ignored.

### 6.2 Adding a New Model

> For the full procedure (the `BaseModel` contract, the `preprocess` and `postprocess`
> stage contracts, a reference for the shared utilities in `drpai/`, a worked example, and
> the bring-up sequence), see [`ADDING_A_MODEL.md`](ADDING_A_MODEL.md). The steps below are
> the summary.

1. Implement a `BaseModel` subclass in `drpai/models/`, with a preprocess config dataclass
   and a postprocess config dataclass.
2. Register it in `drpai/model_registry.py` under a short name.
3. Add the task mapping in `apps/board_runner/inference_runner.py` (`MODEL_TO_TASK`), which
   determines which metric family applies.
4. Add a `models_config.yaml` entry if the model needs a label map or non-default tuning.
   Comment each non-obvious value with its reason.
5. Add a ground-truth dataset under `datasets_ground_truth/` following the contract in
   [`CONTRACTS.md`](CONTRACTS.md), ensuring image filename stems match sample IDs.
6. Add a run entry to `settings.json`.

---

## 7. Error Handling and Exit Codes

Failures are surfaced where they occur, with the board's stderr preserved verbatim at
`reports/<run>/<mode>/board_stderr.log`. A board-side exception is not summarised or reworded by
the host.

| Code | Meaning | Typical cause |
| --- | --- | --- |
| `0` | Success | — |
| `1` | Configuration or usage error | Malformed `settings.json`, unknown `model_key`, missing dataset, invalid run name, mutually exclusive flags. Raised before any board contact. |
| `2` | Sync or ssh failure | Board unreachable, authentication rejected, `workspace` not writable, `rsync` error. |
| `3` | Board-side job failure | Model load failed, MERA error, image decode failure, non-zero exit from `run_job.py`. |
| `4` | Evaluation or profiling failure | Prediction-set contract violation, unmatchable sample under `--strict`, profiling schema mismatch. |
| `5` | One or more runs failed under `--keep-going` | At least one run failed; the others completed. |

---

## Appendix A. Directory Structure

```text
drp-ai-deployment/
├── drpai.py                          host entry point
├── settings.json                     default --config target
├── models_config.yaml                single source of model tuning
├── README.md
├── cli/                              host orchestrator
│   ├── config.py                     settings parsing, precedence merge
│   ├── preflight.py                  pre-board validation
│   ├── remote.py                     ssh / rsync
│   ├── job.py                        job manifest, input staging
│   ├── pipeline.py                   mode dispatch, run loop
│   └── summary.py                    cross-run comparison
├── apps/
│   ├── board_runner/                 board entry point
│   │   ├── run_job.py                job execution
│   │   ├── inference_runner.py       model lifecycle, per-image timing
│   │   ├── resource_profiler.py      CPU and memory measurement
│   │   └── model_config_loader.py    models_config.yaml resolution
│   └── drpai_demo/                   manual on-board debugging
│       └── demo_app.py
├── drpai/                            shared library
│   ├── drp_model.py · runtime.py · model_registry.py
│   ├── models/ · types.py · ops.py · preprocess.py
│   └── visualize.py                  overlay renderer
├── evaluation/                       host-side scoring
│   ├── python_evaluation_tool.py     dataset + prediction set → metrics
│   ├── evaluation_core/              IO, matching, parsing, report writers
│   └── metrics/                      detection, OBB, keypoint metrics
├── profiling/                        host-side performance reporting
├── datasets_ground_truth/            ground-truth datasets per model
├── scripts/                          dataset preparation
└── docs/
    ├── ARCHITECTURE.md               this document
    ├── USAGE.md
    ├── CONTRACTS.md
    └── ADDING_A_MODEL.md             adding a custom model
```

Generated output is written to the report directory selected by `--reports-dir`; its
contents are described in [`USAGE.md`](USAGE.md#5-output).

---

## Appendix B. Related Documents

| Document | Contents |
| --- | --- |
| [`../README.md`](../README.md) | What the project is, environment setup for host and board, quick start. |
| [`USAGE.md`](USAGE.md) | `settings.json` reference, CLI reference, worked examples per model, output layout, troubleshooting. |
| [`CONTRACTS.md`](CONTRACTS.md) | Dataset formats per task, `job.json`, `embedded_prediction_set.json`, the profiling schema, metric definitions, and dataset preparation. |
| [`ADDING_A_MODEL.md`](ADDING_A_MODEL.md) | Adding a custom model: the `BaseModel` contract, the `preprocess` and `postprocess` stage contracts, the `drpai/` utility reference, registration, a worked example, and bring-up. |
