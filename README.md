# NitroRAG

**A C++17 Filtered Vector Search Engine (Threshold-JAG) & CPU Transformer Runtime**

NitroRAG is a systems-engineering project studying two problems from first principles in C++17:

1. **Filtered Vector Search (`Threshold-JAG`)** — a standalone, filter-agnostic graph index based on *Joint Attribute Graphs* (Xu et al., Feb 2026) designed to keep query latency and p99 low across single- and multi-predicate filters without falling back to expensive 2-hop query expansion.
2. **CPU Transformer Runtime** — a lightweight x86 inference runtime implementing `Q8_0` AVX2 kernels, Paged KV-Cache, Radix Prefix Caching, and Continuous Batching.

> Deep design decisions, build algorithms, and microarchitectural profiling live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 1. Filtered Vector Search Engine (Threshold-JAG)

### Core Architecture
Instead of building separate indices per filter type or paying query-time 2-hop expansion costs, NitroRAG unifies a spatial proximity graph and multi-threshold attribute-aware subgraphs inside a single index (`64 Spatial + 92 JAG` unique edges per node):

- **Two-Graph Unified Topology (`512 B` Node):**
  - **Graph 1 (`spatial_helper`, `R = 64`):** Pure spatial Vamana (`100%` attribute threshold).
  - **Graph 2 (`JAG`, `R = 92`):** Disjoint from `spatial_helper` and deduplicated across modalities using the JAG *Line-8 occlusion rule* (Xu et al., Appendix D.3). Every filtered query traverses all `64 + 92` edges with zero subgraph masking or horizon truncation.
- **Empirical Per-Node Quantile Thresholds (Zero Hardcoding):** Each node samples `500` random vectors at build time to compute its exact `{1%, 0%}` attribute-distance quantiles (JAG Section D.3), unifying high- and low-selectivity navigation in one graph.
- **Single-Pass Incremental Build (JAG Algorithm 3):** Single `alpha = 1.2` pass with multi-modal warm vantage-point seeding, thread-local pruning scratchpads, and batched overflow pruning (`OV_LIM = 48`).
- **Lossless Microarchitectural Optimizations (`0.00%` Recall Loss):**
  - Per-vector **INT7 quantization** (`[0, 126]` avoiding signed 16-bit AVX2 `_mm256_maddubs_epi16` overflow) with exact FP32 norm split + **Cauchy-Schwarz quantization error-bound early exit** on final exact `FP32` top-10 reranking.
  - **Huge-page SoA layout** (`128 B` `SQ8VecEntry` + `16 B` `FastMeta`) + **4-way unrolled AVX2 batch dot products**.
  - **L2-resident `VisitedBitset`** (`625 KB` for 5M) + **L1-resident `FlatSearchPool`** + **Zero-Invalid-DC Phase 1/Phase 2** routing.
  - **Hybrid Scan Fallback (`--scan_threshold`):** Optional SIMD slice scan for tiny subsets (analogous to Qdrant's `full_scan_threshold`), or `--scan_threshold 0` for 100% pure graph traversal.

---

## 2. Benchmark 1: 5M `Qdrant/FineWeb-10B` Official Structured Filters

### Methodology & Transparency
- **Hardware:** Intel Core i5-13420H (4 P-Cores, 4 E-Cores, AVX2, 16 GB RAM, Linux).
- **Dataset:** `5,000,000` real vectors and metadata (`dump`, `date`, `language_score`, `token_count`) streamed across 50 chronological Parquet shards of HuggingFace [`Qdrant/FineWeb-10B`](https://huggingface.co/datasets/Qdrant/FineWeb-10B). Due to 16 GB laptop RAM, embeddings (`Alibaba-NLP/gte-multilingual-base`) are truncated to **96D** and unit-normalized; **both Qdrant and NitroRAG index and query the exact same 5M × 96D vectors, metadata, and recomputed exact brute-force cosine ground truth**.
- **Queries:** All 15 official `(Group A..E × Tier low/medium/high)` cells from Qdrant's `queries/gt_structured_filters_k1000.parquet` (MS MARCO v2.1 `test`), yielding **4,458 non-empty queries** (`186–333` valid queries per cell).
- **Qdrant Baseline (v1.20.0, Isolated Single Collection, Default Settings):** `on_disk=False`, `on_disk_payload=False`, default HNSW (`m=16`, `ef_construct=100`, `full_scan_threshold=10000` KB/seg, `6` parallel segments), `INT8` (`always_ram=True`) with `rescore=True, oversampling=3.0`, payload indexes created prior to ingestion, plus Qdrant's built-in **ACORN** (`max_selectivity=0.4`) on multi-predicate Groups `D` and `E`. Latency uses Qdrant's internal Rust server timer (`resp["time"]`), excluding HTTP/client overhead.
- **System Trade-Offs:** Qdrant is a full production database (**`9.2 min`** build, **`1.41 GB`** heap RSS + `1.92 GB` mmap FP32, live CRUD, 6-segment parallel search). NitroRAG is a static in-memory C++17 research engine (**`1.91 hr`** single-pass build, **`6.35 GB`** RSS including pre-faulted `1.92 GB` FP32 and `120 MB` in-RAM posting lists, **1 thread**).

### Results Across All 15 Official Cells

<p align="center">
  <img src="assets/fig1b_multi_predicate_D_E.png" width="900">
</p>

<p align="center">
  <img src="assets/fig1a_single_predicate_A_B_C.png" width="900">
</p>

<p align="center">
  <img src="assets/fig3_speedup_heatmap_and_p99.png" width="900">
</p>

### Summary Table (Matched `≥95%` Recall@10)

| Cell (`ValidQ`) | Predicate | Qdrant v1.20.0 Default *(6 segs, In-RAM)* | Qdrant + ACORN *(v1.20.0)* | NitroRAG JAG *(1 thread; pure graph on 14/15 cells)* | Speedup vs. Qdrant |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A \| low** (333) | `lang_score` | 96.01% @ 2.69 ms (p99 4.96) | — | **95.65% @ 0.51 ms** (p99 0.65) | **5.23×** |
| **A \| med** (333) | `lang_score` | 97.42% @ 4.68 ms (p99 5.95) | — | **96.67% @ 1.75 ms** (p99 2.13) | **2.68×** |
| **A \| high** (333) | `lang_score` | **95.71% @ 2.58 ms** (p99 3.42) | — | 95.17% @ 2.79 ms (p99 3.21) | **Qdrant 1.08×** |
| **B \| low** (333) | `date` | 96.46% @ 2.36 ms (p99 3.09) | — | **96.19% @ 0.50 ms** (p99 0.61) | **4.71×** |
| **B \| med** (327) | `date` | 96.94% @ 2.16 ms (p99 2.96) | — | **98.07% @ 0.85 ms** (p99 1.07) | **2.54×** |
| **B \| high** (203) | `date` | 98.28% @ 1.67 ms (p99 2.41) | — | **98.67% @ 0.68 ms** (p99 0.83) | **2.44×** |
| **C \| low** (333) | `dump` | 96.94% @ 3.09 ms (p99 3.96) | — | **97.72% @ 0.93 ms** (p99 1.14) | **3.32×** |
| **C \| med** (333) | `dump` | 97.33% @ 2.32 ms (p99 3.22) | — | **97.72% @ 0.81 ms** (p99 1.01) | **2.88×** |
| **C \| high** (186) | `dump` | 97.96% @ 1.69 ms (p99 2.51) | — | **98.06% @ 0.70 ms** (p99 0.92) | **2.40×** |
| **D \| low** (333) | `date + dump` | 96.91% @ 3.57 ms (p99 4.67) | 97.15% @ 13.45 ms | **97.51% @ 0.98 ms** (p99 1.19) | **3.65×** *(13.8× vs ACORN)* |
| **D \| med** (333) | `date + dump` | 97.81% @ 2.53 ms (p99 3.54) | 98.71% @ 14.01 ms | **97.48% @ 0.83 ms** (p99 1.02) | **3.05×** *(16.9× vs ACORN)* |
| **D \| high** (201) | `date + dump` | 97.46% @ 1.02 ms (p99 1.46) | 99.20% @ 13.21 ms | **97.86% @ 0.70 ms** (p99 0.86) | **1.45×** *(18.8× vs ACORN)* |
| **E \| low** (333) | `ls + dt + dmp` | 95.65% @ 4.25 ms (p99 5.70) | 95.68% @ 14.93 ms | **96.73% @ 1.01 ms** (p99 1.22) | **4.19×** *(14.7× vs ACORN)* |
| **E \| med** (333) | `ls + dt + dmp` | 96.73% @ 2.87 ms (p99 4.73) | 99.52% @ 20.84 ms | **97.36% @ 1.55 ms** (p99 1.85) | **1.86×** *(13.5× vs ACORN)* |
| **E \| high** (211) | `ls + dt + dmp` | 99.38% @ 2.01 ms *(full scan)* | 99.95% @ 2.24 ms *(p99 16.3)* | **96.45% @ 1.15 ms** *(pure graph `scan=0`)*<br>**99.24% @ 0.66 ms** *(hybrid `scan=20K`)* | **1.75×** *(pure graph)*<br>**3.04×** *(hybrid)* |

**Key Observations:**
- **Pure-Graph JAG (`scan=0`) vs. ACORN:** On multi-predicate filters (`D`, `E`), Qdrant's ACORN reaches high recall (`95.7%–100%`) via 2-hop query-time expansion at `13–21 ms` (`16–31 ms` p99). JAG shifts that connectivity cost to build time, achieving `96.5%–98.1%` recall in `0.70–1.55 ms` (`0.86–1.85 ms` p99).
- **Where Qdrant Wins (`A | high`):** Qdrant wins `1.08×` on `A | high` (`~10%` `lang_score` selectivity) because `lang_score` received the smallest JAG edge budget (`18/92`), while Qdrant builds dedicated payload links per indexed field.

---

## 3. Benchmark 2: 1M `Deep-Image-96` Full Selectivity Sweep (`100% → 0.002%`)

Evaluated with `nitro_jag_standalone.cpp` (`64 Spatial + 92 JAG`, single-pass build = `1,001.7 s`, `1,370 MB` RAM, hybrid `scan_threshold=20000`) vs. Qdrant Production defaults (server-side Rust timer):

| Selectivity | Valid Docs | NitroRAG Single-Pass | Qdrant Production (Default) | Speedup |
| :--- | :---: | :--- | :--- | :--- |
| **100%** | 1,000,000 | **95.00% @ 0.687 ms** (1,344 QPS) | 96.00% @ 3.591 ms *(ef=512)* | **5.23×** |
| **50%** | 500,000 | **97.02% @ 1.774 ms** (563 QPS) | 96.44% @ 4.971 ms *(ef=512)* | **2.80×** |
| **10%** | 100,000 | **96.44% @ 1.342 ms** (737 QPS) | 96.08% @ 2.059 ms *(ef=256)* | **1.53×** |
| **4.5%** | 45,000 | **95.82% @ 1.413 ms** (700 QPS) | 95.22% @ 8.162 ms *(ef=2048)* | **5.78×** |
| **2.0%** | 20,000 | **100.00% @ 0.204 ms** (4,413 QPS) | 84.86% @ 2.926 ms *(ef=512)* | **14.3×** |
| **0.5%** | 5,000 | **100.00% @ 0.045 ms** (21,709 QPS) | 100.00% @ 4.928 ms | **109×** |
| **0.002%** | 20 | **100.00% @ 0.002 ms** (425K QPS) | 95.02% @ 0.385 ms | **192×** |

---

## 4. CPU Transformer Runtime

NitroRAG also includes a standalone x86 CPU LLM serving runtime (`src/Inference/`, `src/Memory/`) featuring:
- **Block-wise `Q8_0` Quantization & AVX2 GEMV/Attention kernels**
- **Paged KV-Cache** (fixed-size virtual memory blocks to eliminate contiguous pre-allocation fragmentation)
- **Radix Prefix Caching** ($O(1)$ shared prefix block reuse across requests)
- **Continuous Batching** with iteration-level scheduling and chunked prefill

<p align="center">
  <img src="assets/architecture.svg" width="850">
</p>

---

## 5. Quick Start & Reproduction

**Prerequisites:** GCC (`-O3 -march=native -fopenmp`, AVX2), Python 3.10+, Qdrant v1.20.0.

```bash
# 1. Stream 5M x 96D real vectors/metadata & compute exact brute-force GT for all 15 FineWeb-10B cells
python3 build_official_qdrant_fineweb_5m.py 5000000 96 333

# 2. Benchmark Qdrant v1.20.0 Default (In-RAM, oversampling=3.0, + ACORN on D/E) & export binary queries
python3 run_qdrant_production_default_5m.py --mode default --oversampling 3.0

# 3. Compile & run NitroRAG Threshold-JAG (Pure Graph & Hybrid)
g++ -O3 -march=native -fopenmp nitro_fineweb_5m_final.cpp -o nitro_fineweb_5m_final
./nitro_fineweb_5m_final --scan_threshold 0       # 100% pure graph traversal
./nitro_fineweb_5m_final --scan_threshold 20000   # Hybrid (matches Qdrant full_scan_threshold)

# 4. Regenerate all benchmark figures
python3 generate_fineweb_5m_plots.py
```
Known Limitations

    Static Index & Build Cost: Single-pass JAG construction takes ~1.91 hr on 5M vectors (vs. 9.2 min for Qdrant HNSW) and does not yet support streaming online updates/deletions.

    Memory Footprint: Higher per-node degree (156 edges) + pre-faulted FP32 rerank vectors require 6.35 GB RAM at 5M × 96D.

    CPU-Only / Single-Node: Strictly x86 AVX2 local execution (no distributed sharding, WAL, or GPU backend).

References

    JAG: H. Xu, G. Blelloch, L. Dhulipala, L. Gottesbüren, R. Jayaram, J. Łącki, JAG: Joint Attribute Graphs for Filtered Nearest Neighbor Search, arXiv:2602.10258, Feb 2026.

    DiskANN: S. J. Subramanya et al., DiskANN: Fast Accurate Billion-point Nearest Neighbor Search on a Single Node, NeurIPS 2019.

    Qdrant FineWeb-10B: Qdrant/FineWeb-10B Structured Filter Benchmark.

    vLLM / llama2.c: W. Kwon et al., PagedAttention, SOSP 2023; A. Karpathy, llama2.c.
