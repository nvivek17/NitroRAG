# NitroRAG

### A C++17 Vector Search & CPU Inference Engine Built from First Principles

NitroRAG is a systems-engineering project exploring the interaction between
approximate nearest-neighbor search, metadata filtering, CPU microarchitecture,
and memory management.

The project consists of two tightly optimized components:

- **Filtered Vector Search Engine** — a custom graph-based ANN engine designed
  for highly selective conjunctive queries.
- **CPU Transformer Runtime** — a lightweight inference runtime exploring
  quantization, paged KV-cache management, prefix caching, and continuous
  batching.

The primary research question behind the vector-search system is:

> How can an ANN graph preserve navigability when metadata filters become so
> selective that the valid portion of the graph becomes effectively fragmented?

---

## Why I Built This

Modern LLM applications are composed of three major subsystems: retrieval, inference, and serving. Most educational projects focus on one of these independently (e.g., building a toy neural network or a basic vector search script). NitroRAG explores how these systems interact inside a unified architecture.

The goal was to study the interaction between retrieval, scheduling, memory management, and CPU execution under concurrent workloads. When integrated, specific hardware bottlenecks are exposed: cache inefficiencies during prefill, memory fragmentation under concurrent load, and graph routing degradation during multi-attribute searches.

Modern vector databases must simultaneously optimize:

- vector similarity search,
- metadata filtering,
- memory locality,
- cache behavior,
- branch prediction,
- and tail latency.

These concerns become particularly interesting under **highly selective
conjunctive filters**, where only a tiny fraction of the dataset satisfies the
query predicate.

NitroRAG explores this problem from the hardware level upward rather than
treating the ANN index as a black box.

The implementation is written primarily in C++17 and uses explicit control over
memory layout, SIMD execution, prefetching, allocation, and graph traversal.

---
## System Architecture
<p align="center">
  <img src="assets/architecture.svg"
       width="900">
</p>


# 1. Filtered Vector Search Engine

## Joint Attribute Graph (JAG)

NitroRAG implements a **4-way multiplexed Joint Attribute Graph** designed to
maintain multiple complementary routing signals within a single graph.

The four routing lanes capture:

1. **Category similarity**
2. **Range similarity**
3. **Vector similarity**
4. **Joint attribute/vector similarity**

The graph uses a fixed degree budget distributed across these lanes rather than
maintaining completely independent indexes for every metadata dimension.

### Key design features

#### 4-Way Lane Routing

A degree budget of `R=100` is distributed across four specialized graph lanes.

The goal is to preserve useful traversal paths when a conjunction of metadata
predicates makes the valid search space extremely sparse.

#### Continuous Attribute Routing

Continuous attributes are incorporated into graph routing using global
Z-score normalization.

This provides a common scale between heterogeneous attribute differences and
allows range constraints to influence traversal without converting continuous
attributes into large discrete indexes.

A semantic-tolerance tie-breaker is used when candidate routing scores are
close.

#### Allocation-Free Query Hot Path

The query path avoids repeated heap allocation by using:

- thread-local workspaces,
- reusable candidate buffers,
- `uint32_t` generation/tag arrays for visited-state tracking.

Visited-state resets therefore avoid clearing the entire array between queries.

#### Memory-Level Parallelism

The search kernel explicitly separates memory access from arithmetic work.

The implementation uses:

- tiled `__builtin_prefetch` lookahead,
- manually structured candidate processing,
- cache-conscious metadata placement,
- AVX2 vectorized distance/evaluation kernels.

The objective is to increase outstanding memory operations while the CPU is
performing distance and predicate calculations.

#### AVX2 Metadata Evaluation

Categorical attributes are packed into fixed-width integer arrays and evaluated
using AVX2 comparison instructions.

This allows multiple attribute predicates to be evaluated simultaneously
instead of processing each field independently.

---

# 2. CPU Transformer Runtime

NitroRAG also contains a lightweight CPU inference runtime for experimenting
with memory management and serving behavior.

### Quantized Inference

Implements block-wise Q8_0 quantization and AVX2-accelerated numerical kernels.

### Paged KV Cache

The KV cache is divided into fixed-size virtual pages rather than allocating a
single contiguous buffer for the maximum sequence length.

This reduces internal fragmentation and allows memory to be managed
independently across requests.

### Prefix Caching

Repeated prefixes can share previously computed state using hash-based prefix
lookup.

### Continuous Batching

Requests are scheduled at the iteration level with chunked prefill to improve
resource utilization while limiting head-of-line blocking.

---
## 🔄 Query Lifecycle

<p align="center">
  <img src="assets/Query Lifecycle.svg"
       width="900">
</p>

1. **Client Gateway:** Python parses natural language into structured intents and embeds the query.
2. **Retriever:** C++ Vector DB traverses the Joint Attribute Graph to find context.
3. **Prompt Assembly:** Gateway concatenates retrieved document tokens with the user's prompt.
4. **Prefix Cache:** Inference Engine hashes the prompt to locate shared memory blocks in $O(1)$ time.
5. **Prefill / PagedAttention:** Engine computes missing tokens and allocates physical memory pages.
6. **Continuous Scheduler:** Request is injected into the active batch for decoding.
7. **Decode & Response:** Tokens are generated via AVX2 kernels and streamed over TCP back to the user.

---

### Benchmark Methodology

- **Hardware:** Intel Core i5-13420H (4 P-Cores, 4 E-Cores, 16 GB RAM)
- **Dataset:** 1,000,000 unique vectors (Deep-Image-96)
- **Metadata:** 7 categorical fields + 1 continuous `price` field
- **Execution:** Strict serial single-threaded execution
- **Qdrant:** Server-side latency measurement to exclude Python/gRPC client
  overhead
- **Search budgets:** Equivalent `ef` / `L` budgets where applicable
- **Metric:** Recall@10 and server-side p50 query latency
- **Selectivity:** Number of documents satisfying the target filter divided
  by the 1M-document corpus

> **Important:** These are implementation-level benchmarks on the stated
> hardware and workload, not a claim that NitroRAG is universally faster than
> Qdrant. The purpose is to study the behavior of different filtered-search
> architectures under extreme selectivity.

Qdrant full_scan_threshold locked to 32 KB to prevent brute-force exact-scan
### Fine-Grained Selectivity Sweep

The table below reports representative points from the complete sweep.
Qdrant's full FHNSW and ACORN sweep is included alongside NitroRAG so that
recall/latency trade-offs can be compared directly.

| Selectivity | Valid Docs | Qdrant FHNSW | ACORN | NitroRAG JAG |
|:------------|----------:|:-------------|:------|:-------------|
| **4.500%** | 45,000 | ef=512<br>Recall **99.18%**<br>p50 **3.693 ms** | ef=64<br>Recall **99.72%**<br>p50 **12.520 ms** | L=512<br>Recall **81.70%**<br>p50 **2.851 ms** |
| **4.500%** | 45,000 | ef=1024<br>Recall **99.86%**<br>p50 **6.131 ms** | ef=64<br>Recall **99.72%**<br>p50 **12.520 ms** | L=1024<br>Recall **92.44%**<br>p50 **5.299 ms** |
| **2.000%** | 20,000 | ef=512<br>Recall **98.10%**<br>p50 **3.454 ms** | ef=64<br>Recall **99.84%**<br>p50 **12.024 ms** | L=512<br>Recall **82.36%**<br>p50 **2.366 ms** |
| **2.000%** | 20,000 | ef=1024<br>Recall **99.28%**<br>p50 **6.066 ms** | ef=64<br>Recall **99.84%**<br>p50 **12.024 ms** | L=1024<br>Recall **94.36%**<br>p50 **4.466 ms** |
| **1.000%** | 10,000 | ef=512<br>Recall **96.16%**<br>p50 **3.433 ms** | ef=64<br>Recall **99.90%**<br>p50 **13.608 ms** | L=512<br>Recall **87.06%**<br>p50 **2.337 ms** |
| **1.000%** | 10,000 | ef=1024<br>Recall **98.16%**<br>p50 **5.670 ms** | ef=64<br>Recall **99.90%**<br>p50 **13.608 ms** | L=1024<br>Recall **96.22%**<br>p50 **4.143 ms** |
| **0.500%** | 5,000 | ef=512<br>Recall **94.06%**<br>p50 **4.125 ms** | ef=64<br>Recall **100.00%**<br>p50 **13.156 ms** | L=512<br>Recall **90.82%**<br>p50 **2.023 ms** |
| **0.500%** | 5,000 | ef=1024<br>Recall **95.62%**<br>p50 **5.301 ms** | ef=64<br>Recall **100.00%**<br>p50 **13.156 ms** | L=1024<br>Recall **96.96%**<br>p50 **3.846 ms** |
| **0.200%** | 2,000 | ef=512<br>Recall **48.94%**<br>p50 **3.625 ms** | ef=64<br>Recall **100.00%**<br>p50 **11.465 ms** | L=512<br>Recall **91.40%**<br>p50 **1.865 ms** |
| **0.200%** | 2,000 | ef=1024<br>Recall **48.94%**<br>p50 **3.452 ms** | ef=64<br>Recall **100.00%**<br>p50 **11.465 ms** | L=1024<br>Recall **92.76%**<br>p50 **3.571 ms** |
| **0.100%** | 1,000 | ef=512<br>Recall **38.84%**<br>p50 **2.325 ms** | ef=64<br>Recall **100.00%**<br>p50 **9.890 ms** | L=512<br>Recall **83.56%**<br>p50 **1.167 ms** |
| **0.100%** | 1,000 | ef=1024<br>Recall **38.84%**<br>p50 **2.331 ms** | ef=64<br>Recall **100.00%**<br>p50 **9.890 ms** | L=1024<br>Recall **88.98%**<br>p50 **1.425 ms** |
| **0.050%** | 500 | ef=512<br>Recall **7.32%**<br>p50 **2.010 ms** | ef=64<br>Recall **99.98%**<br>p50 **13.037 ms** | L=512<br>Recall **78.90%**<br>p50 **0.754 ms** |
| **0.050%** | 500 | ef=1024<br>Recall **7.32%**<br>p50 **2.188 ms** | ef=64<br>Recall **99.98%**<br>p50 **13.037 ms** | L=1024<br>Recall **95.10%**<br>p50 **1.695 ms** |
| **0.020%** | 200 | ef=512<br>Recall **3.30%**<br>p50 **1.904 ms** | ef=64<br>Recall **98.36%**<br>p50 **8.916 ms** | L=512<br>Recall **80.54%**<br>p50 **0.793 ms** |
| **0.020%** | 200 | ef=1024<br>Recall **3.30%**<br>p50 **1.900 ms** | ef=64<br>Recall **98.36%**<br>p50 **8.916 ms** | L=1024<br>Recall **94.64%**<br>p50 **1.834 ms** |
| **0.010%** | 100 | ef=512<br>Recall **6.84%**<br>p50 **2.829 ms** | ef=64<br>Recall **92.18%**<br>p50 **7.312 ms** | L=512<br>Recall **77.24%**<br>p50 **0.811 ms** |
| **0.010%** | 100 | ef=1024<br>Recall **6.84%**<br>p50 **3.080 ms** | ef=64<br>Recall **92.18%**<br>p50 **7.312 ms** | L=1024<br>Recall **86.02%**<br>p50 **1.838 ms** |
| **0.005%** | 50 | ef=512<br>Recall **9.34%**<br>p50 **2.565 ms** | ef=64<br>Recall **81.48%**<br>p50 **5.478 ms** | L=512<br>Recall **72.34%**<br>p50 **0.809 ms** |
| **0.005%** | 50 | ef=1024<br>Recall **9.34%**<br>p50 **2.694 ms** | ef=64<br>Recall **81.48%**<br>p50 **5.478 ms** | L=1024<br>Recall **78.34%**<br>p50 **1.863 ms** |
| **0.002%** | 20 | ef=512<br>Recall **15.30%**<br>p50 **2.611 ms** | ef=64<br>Recall **45.44%**<br>p50 **3.490 ms** | L=512<br>Recall **69.12%**<br>p50 **0.818 ms** |
| **0.002%** | 20 | ef=1024<br>Recall **15.30%**<br>p50 **2.479 ms** | ef=64<br>Recall **45.44%**<br>p50 **3.490 ms** | L=1024<br>Recall **76.34%**<br>p50 **1.834 ms** |


> **Note:** The complete sweep contains additional search-budget points
> (`ef/L = 128, 256, 512, 1024, 2048`) and is available in
> [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### What the Sweep Shows

Three distinct operating regimes emerge from the selectivity sweep:

**1. Moderate selectivity — recall can be purchased with compute**

At 0.5–4.5% selectivity, both FHNSW and NitroRAG improve recall as their search
budget increases. ACORN reaches near-perfect recall even at its lowest tested
`ef=64`, but with substantially higher query latency.

NitroRAG operates at considerably lower latency across the tested budgets, while
its recall remains below ACORN in this regime. Increasing `L` provides a
latency-for-recall trade-off, with NitroRAG reaching **96.96% recall at 0.5%
selectivity with L=1024**.

**2. Extreme selectivity — FHNSW begins to collapse**

Below approximately 0.2% selectivity, FHNSW recall deteriorates sharply and
additional `ef` provides little or no improvement.

For example, at 0.05% selectivity, FHNSW remains at only **7.32% recall** even
with `ef=2048`.

NitroRAG also loses recall as the valid intersection becomes increasingly
sparse, but its query latency remains substantially lower across the tested
budgets. At 0.05% selectivity, NitroRAG reaches **95.10% recall at L=1024 with
a 1.695 ms p50**, compared with FHNSW's 7.32% recall at 2.188 ms.

**3. ACORN — high recall with a latency trade-off**

ACORN maintains substantially higher recall than FHNSW and NitroRAG across most
of the extreme-filter regime. In this benchmark, ACORN achieves this recall
starting from its lowest tested budget, `ef=64`, but with significantly greater
query-time cost.

For example, at 0.10% selectivity:

- **FHNSW:** 6.84% recall @ `ef=2048`, 2.341 ms
- **ACORN:** 100.00% recall @ `ef=64`, 9.890 ms
- **NitroRAG:** 86.02% recall @ `L=1024`, 1.838 ms

At 0.05% selectivity:

- **FHNSW:** 7.32% recall @ `ef=2048`, 2.188 ms
- **ACORN:** 99.98% recall @ `ef=64`, 13.037 ms
- **NitroRAG:** 95.10% recall @ `L=1024`, 1.695 ms

At the most selective tested point, 0.002%:

- **FHNSW:** 15.30% recall @ `ef=2048`, 2.517 ms
- **ACORN:** 45.44% recall @ `ef=64`, 3.490 ms
- **NitroRAG:** 76.34% recall @ `L=1024`, 1.834 ms

These results illustrate the central trade-off explored by NitroRAG:

> **Query-time multi-hop exploration can recover substantial recall, but this
> comes with additional latency. Attribute-aware routing can instead shift
> more of the filtering/navigation work into the graph structure itself,
> reducing query-time work.**

Importantly, the sweep does **not** show NitroRAG universally outperforming
ACORN on recall. Rather, it shows a different operating point: **lower query
latency with competitive recall, particularly as filter selectivity becomes
extreme.**

### Selected Extreme-Filter Comparison

The following table compares the highest tested NitroRAG operating point
(`L=1024`) against Qdrant FHNSW at `ef=2048` and ACORN at its lowest tested
budget (`ef=64`).

| Selectivity | System | Budget | Recall@10 | p50 |
|:------------|:-------|-------:|----------:|----:|
| **0.10%** | Qdrant FHNSW | `ef=2048` | 38.84% | 2.341 ms |
| **0.10%** | Qdrant ACORN | `ef=64` | **100.00%** | 9.890 ms |
| **0.10%** | **NitroRAG JAG** | **`L=1024`** | **88.98%** | **1.425 ms** |
| **0.05%** | Qdrant FHNSW | `ef=2048` | 7.32% | 2.179 ms |
| **0.05%** | Qdrant ACORN | `ef=64` | **99.98%** | 13.037 ms |
| **0.05%** | **NitroRAG JAG** | **`L=1024`** | **95.10%** | **1.695 ms** |
| **0.02%** | Qdrant FHNSW | `ef=2048` | 3.30% | 1.905 ms |
| **0.02%** | Qdrant ACORN | `ef=64` | **98.36%** | 8.916 ms |
| **0.02%** | **NitroRAG JAG** | **`L=1024`** | **94.64%** | **1.834 ms** |
| **0.01%** | Qdrant FHNSW | `ef=2048` | 6.84% | 2.828 ms |
| **0.01%** | Qdrant ACORN | `ef=64` | **92.18%** | 7.312 ms |
| **0.01%** | **NitroRAG JAG** | **`L=1024`** | **86.02%** | **1.838 ms** |
| **0.005%** | Qdrant FHNSW | `ef=2048` | 9.34% | 2.802 ms |
| **0.005%** | Qdrant ACORN | `ef=64` | **81.48%** | 5.478 ms |
| **0.005%** | **NitroRAG JAG** | **`L=1024`** | **78.34%** | **1.863 ms** |
| **0.002%** | Qdrant FHNSW | `ef=2048` | 15.30% | 2.517 ms |
| **0.002%** | Qdrant ACORN | `ef=64` | **45.44%** | 3.490 ms |
| **0.002%** | **NitroRAG JAG** | **`L=1024`** | **76.34%** | **1.834 ms** |

**Key observation:** As selectivity reaches the extreme tail, NitroRAG's
latency remains relatively stable while its recall becomes competitive with
—or, at 0.002%, exceeds—the measured ACORN recall. This is the primary result
of the sweep, rather than a claim of universal superiority over ACORN.

### Key Takeaway

NitroRAG is not attempting to replace Qdrant across every workload.

The experiment targets a narrower question:

> **Can attribute-aware graph construction reduce the cost of filtered
> nearest-neighbor search when the valid result set becomes extremely sparse?**

On this workload, the answer is promising. NitroRAG maintains substantially
lower p50 latency than ACORN while retaining useful recall deep into the
extreme-selectivity regime. At 0.002% selectivity, NitroRAG reaches 76.34%
recall at 1.834 ms, compared with 45.44% recall at 3.490 ms for ACORN.

The trade-off is explicit: **ACORN prioritizes recall; NitroRAG prioritizes
low query-time work and predictable latency.**

More details on Benchmarks, Architecture and Methodology is in `docs/ARCHITECTURE.md`

This is the architectural trade-off investigated by the project, rather than
a claim of general superiority over production vector databases.
---

# Microarchitectural Optimization

A significant part of the project focused on understanding where the query
latency was actually being spent.

The search kernel was optimized using:

- AVX2 SIMD distance and predicate evaluation
- cache-conscious data layout
- explicit prefetch lookahead
- reusable thread-local query workspaces
- generation-based visited arrays
- reduced branch and allocation overhead
- memory-access pipelining

The optimization process was driven by profiling and repeated latency
measurements rather than only algorithmic complexity.

---

# Design Evolution

NitroRAG evolved through several iterations.

### V1 — Contiguous Memory

Initial implementation used straightforward contiguous allocations.

This provided simple memory management but created scalability limitations for
the inference runtime.

### V2 — Paged KV Cache

Introduced fixed-size KV-cache pages to remove the requirement for large
contiguous allocations.

This improved memory utilization but introduced additional pointer chasing.

### V3 — SIMD & Prefix Caching

Added AVX2 numerical kernels and prefix caching to recover compute efficiency
and reduce repeated work.

### V4 — Continuous Batching

Introduced iteration-level scheduling and chunked prefill to improve CPU
utilization across concurrent requests.

### V5 — Joint Attribute Graph

The vector-search architecture was redesigned around the 4-way JAG topology,
followed by microarchitectural optimization of the traversal and candidate
evaluation kernels.

---

# Repository Structure

```text
NitroRAG/
├── README.md
├── docs/
│   └── ARCHITECTURE.md
├── src/
│   ├── VectorDB/
│   ├── Inference/
│   └── Memory/
└── scripts/
    ├── benchmarks/
    ├── data_generation/
    └── quantization/

```

---

##  Quick Start

**Prerequisites:** GCC with AVX2 and OpenMP support, Python 3.10+.

```bash
# 1. Compile the microservices
g++ -O3 -march=native -ffast-math -fopenmp src/Server_VectorDB.cpp -o vector_db
g++ -O3 -march=native -ffast-math -fopenmp src/Server_Inference.cpp -o engine

# 2. Quantize model weights (FP32 -> Int8)
python scripts/quantize_bin.py

# 3. Boot the backend
./vector_db & 
./engine &

# 4. Start the client
python scripts/agent.py
```

---

##  Known Limitations

*   **CPU-Only:** Optimized strictly for x86 CPUs. No CUDA/GPU backend.
*   **Model Support:** Hardcoded for Llama-2/3 style decoder-only architectures.
*   **Static Graph:** The Vector DB does not support real-time streaming insertions/deletions.
*   **Quantization:** Uses simple Block-Wise Q8_0 quantization. Does not support advanced methods like AWQ/GPTQ.
*   **Single Node:** Services run locally; no RDMA or distributed multi-node clustering implemented.

##  Future Work

*   **Anisotropic Quantization:** Integrating ScaNN-style anisotropic vector quantization to minimize recall degradation while enabling higher compression ratios for billion-scale vector indices.
*   **Pre-Retrieval Query Expansion (HyDE):** Routing queries through a lightweight draft model for intent restructuring prior to embedding generation.
*   **Speculative Decoding:** Implementing a draft-model continuous batching loop to accelerate single-user token generation.
*   **Streaming Vamana:** Supporting online vector insertions and deletions through incremental graph maintenance, eliminating the need for complete index reconstruction after dataset updates.
 
## 📚 References

*   [llama2.c](https://github.com/karpathy/llama2.c) (Andrej Karpathy)
*   [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023)
*   [JAG: Joint Attribute Graphs for Filtered Nearest Neighbor Search](https://arxiv.org/abs/2402.10258) (Xu et al., 2024)
*   [DiskANN: Fast Accurate Billion-point Nearest Neighbor Search](https://arxiv.org/abs/1912.01623) (Subramanya et al., 2019)
