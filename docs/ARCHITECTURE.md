***
# NitroRAG: Engineering Design Review

This document outlines the architecture, design decisions, trade-offs, and empirical evaluations of the NitroRAG system. It is structured as an engineering design document to provide transparency into the iteration process from naive implementations to the final architecture.

## 📑 Contents
1. [Motivation & Scope](#1-motivation--scope)
2. [System Walkthrough](#2-system-walkthrough)
3. [Subsystem I: Vector Database (JAG)](#3-subsystem-i-vector-database-jag)
4. [Subsystem II: Paged Memory Manager](#4-subsystem-ii-paged-memory-manager)
5. [Subsystem III: Inference & Scheduler](#5-subsystem-iii-inference--scheduler)
6. [Subsystem IV: Networking](#6-subsystem-iv-networking)
7. [Alternatives Considered](#7-alternatives-considered)
8. [Why Not...?](#8-why-not)
9. [Empirical Benchmarks](#9-empirical-benchmarks)
10. [Lessons Learned (Failures)](#10-lessons-learned)
11. [Future Research](#11-future-research)
12. [Appendix: Memory Layouts](#12-appendix-memory-layouts)

---

## 1. Motivation & Scope

NitroRAG was developed to explore the physical hardware constraints of serving LLMs and retrieving vectors on CPU architectures. 

**Design Principles:**
1. **Minimize Memory Movement:** CPU inference is primarily limited by memory bandwidth rather than arithmetic throughput.
2. **Avoid Unnecessary Allocations:** Static allocation leads to OOM; dynamic allocation leads to latency. Pre-allocate and map.
3. **Separate Retrieval from Inference:** Storage scaling and Compute scaling require independent process topologies.
4. **Measure Before Optimizing:** Rely on hardware profiling rather than theoretical assumptions.

**Scope Limitation:** NitroRAG is not intended to replace production systems like vLLM or Milvus. It is an exploration from first principles to understand the underlying mechanics of these systems without abstracted framework overhead.

---

## 2. System Walkthrough

<p align="center">
  <img src="../assets/architecture.svg"
       width="900">
</p>

### Query Lifecycle
1. **Client Gateway:** Natural language is parsed into structured metadata (e.g., `Category=Security`, `Year>2024`) and embedded.
2. **Retrieval Phase:** C++ Vector DB traverses a multiplexed graph, routing through attribute-specific edges.
3. **Prefix Caching:** The Inference Engine hashes the prompt against the Radix cache to locate shared physical memory blocks.
4. **Chunked Prefill:** The scheduler injects the prompt into the active batch, computing KV states via GEMM AVX2 operations.
5. **Decode:** The engine iterates token-by-token (GEMV), dynamically requesting 16-token physical pages until `<EOS>`.

---

## 3. Subsystem I: Vector Database (JAG)

*Relevant Files: `src/JAG_new.cpp`, `src/Server_VectorDB.cpp`*

<p align="center">
  <img src="../assets/Graph Routing.svg"
       width="900">
</p>

### Design Problem
Executing highly selective conjunctive queries (`Subset AND Range`) on approximate nearest neighbor (ANN) graphs without performing full database scans.

In standard Approximate Nearest Neighbor (ANN) search, graphs like HNSW or Vamana are built purely on spatial distance (e.g., L2 or Cosine). When users apply highly selective metadata filters (e.g., Category = Shoes AND Price < $50), standard filtered routing algorithms there we see Graph Shattering occurs

Now one of the well known solution is to use 2-hop algorithm Like `ACORN`. 

It expands the search radius. If a node doesn't match the filter, it checks the neighbors of the neighbors. This bridges the shattered islands and restores 100% recall. The trade-off is catastrophic latency: evaluating thousands of invalid 2-hop neighbors causes query times to spike from 2ms to 80ms+ But the problem is that it behaves like Fallback it cant solve the structural bottleneck in graph.Like when we reach extemely low selectivity ACORN's Recall becomes constant It cant improve even when it's search budget is increased.



One of the goals of NitroRAG was to solve this problem fix the graph architecture so that it doesnot require 2-hop algorithms just increase in it's search budget to increase it's recall.


### Iteration 1: Filtered Vamana (OOD-DiskANN)
*   **Approach:** Implemented strict subset pruning: $L(p) \cap L(c) \subseteq L(v)$.
*   **Why it failed:** Under strict memory budgets ($R=64$), rare labels were starved of edges. The graph shattered, yielding <5% recall on uncorrelated datasets.
*   **Attempted Fix:** Designed a dynamic quota system that partitioned edges proportionally to label frequency. This fixed subset routing but completely failed when introducing continuous range variables.

### Iteration 2: Multiplexed Joint Attribute Graphs (JAG)
We abandoned strict boolean pruning for continuous navigational guidance.
1. **Z-Score Normalization:** The database runs an $O(N)$ Monte Carlo sampling phase during startup to compute the global standard deviations ($\sigma$) of all attributes. Distances are evaluated using a normalized L1 penalty: `(Hamming / sigma_subset)` for subset penalty and  `(RangeDist / sigma_range)` for range penalty.
2. **Heterogeneous Edge Multiplexing:** The degree budget ($R=64$) is explicitly partitioned into 3 lanes during `RobustPrune`: 32 Vector edges, 16 Subset edges, 16 Range edges.
**Why it failed:** Under strict memory budgets ($R=64$), edge partioning such as only 16 edges for subset penalty and 16 edges for range penalty is very low .This gave poor results than expected due to degree budget


### Iteration 3: 4-Way Lane Joint Attribute Graphs (JAG)

2. **4-Lane:** Now the degree budget is set to ($R=100$) is explicitly partitioned into 4 lanes during `RobustPrune`: 21 Vector edges, 21 Subset edges, 21 Range edges and 37 Mixed Penalty (Range + Subset) Edges

3,**Semantic Tolerance Tie-Breaker:** Continuous float penalties destroy priority queue ties, ignoring spatial geometry. We enforce a 0.01f semantic tolerance band. If two nodes have a penalty within 1% of a standard deviation of each other, they tie, and the queue sorts them strictly by physical v_dist. This restores spatial locality and prevents cache-thrashing random walks.
**Why it failed:** 
When benchmarking against QDRANT's ACORN in `1M deep-image-96` The 3 lane Idea failed for Mixed Queries because it's degree budget is small R=64 and In build time It built like Good Range Node and Good Subset Nodes But when a mixed query is given It needs traverse based on both Good subset as well as Good Range nodes instead on Very good Range and bad subset node and vice versa.


### Chosen Design: 4-Way Lane Joint Attribute Graphs (JAG) 

1. **Z-Score Normalization:** The database runs an $O(N)$ Monte Carlo sampling phase during startup to compute the global standard deviations ($\sigma$) of all attributes. Distances are evaluated using a normalized L1 penalty: `(Hamming / sigma_subset) + (RangeDist / sigma_range)`. Notice that here now we are combining penalty so there are no longer separate subset penalty and separate range penalty , they got merged into one mixed metadata penalty
2. **Heterogeneous Edge Multiplexing:** The degree budget ($R=100$) is explicitly partitioned into 4 lanes during `RobustPrune`: 21 Vector edges, 21 Subset edges, 21 Range edges and 37 Mixed Penalty (Range + Subset) Edges

**Vector Lane (21 edges):** Built using only spatial L2 distance. Acts as the macro-bridge across different categorical islands.
**Category Lane (21 edges):** Built to strictly minimize categorical mismatches.
**Range Lane (21 edges):** Built to strictly minimize continuous price differences.
**Joint Lane (37 edges):** Built using the combined penalty to optimize for complex conjunctions.

### Trade-offs
*   **Pros:** Prevents local minima plateaus during `AND` queries. Provides a smooth routing gradient.
*   **Cons:** Doubles the indexing build time, as `RobustPrune` must be evaluated against 4 distinct comparators.
---

---

3. **Micro-Architecture & Hardware Sympathy**

Algorithm design is irrelevant if the CPU is starved for data. NitroRAG is written in bare-metal C++17, explicitly targeting L1/L2 cache topologies and Memory-Level Parallelism (MLP).
**Cache Aligned Structs:** The Nitro_DiskNode is strictly alignas(1024). Metadata (categories, price, num_neighbours) is packed into the first 64 bytes. This guarantees the routing metadata is fetched in a single L1 cache line. The heavy 384-byte vector_data is pushed to the bottom of the struct.
**Semantic Short-Circuit:** During greedy search, we evaluate the 16-byte metadata penalty first. If the penalty proves the candidate is mathematically non-competitive for the priority queue, we continue immediately. We never fetch the 384-byte vector from DRAM and we never execute AVX2 math.
**Prefetching (MLP):** Calling __builtin_prefetch on the immediate next node causes pipeline stalls. We pipeline prefetches to node[i+2], forcing the CPU's Line Fill Buffers to fetch concurrent memory streams while the ALU processes current distances.
**Zero-Allocation :** Replacing std::vector::clear() and new/malloc on the hot path. We allocate ThreadWorkspace arenas once at boot. Visited nodes are tracked via a uint32_t query_id tag array, completely eliminating O(N) memory-zeroing overhead between queries.

**SIMD Metadata Evaluation:** The 7 categorical integers and the wildcard padding are packed into an alignas(32) int32_t[8] array. This allows us to load the entire metadata block via _mm256_loadu_si256 and evaluate multi-label overlaps using _mm256_cmpeq_epi32 and popcnt in exactly 4 CPU cycles.
---

## 4. Subsystem II: Paged Memory Manager

*Relevant Files: `src/PagedMemory.hpp`*
<p align="center">
  <img src="../assets/Paged Attention.svg"
       width="900">
</p>

### Design Problem
Standard LLM inference statically allocates KV-cache arrays up to `max_seq_len` for every request, leading to massive internal fragmentation and OOM crashes under high concurrency.

### Chosen Design: PagedAttention & Radix Hashing
1. **Block Allocator:** Pre-allocates a massive contiguous RAM pool at boot. Divides memory into 16-token physical blocks.
2. **Radix-Style Hash Router:** Implements a rolling FNV-1a 64-bit hash. `Hash = FNV(Parent_Hash ^ Tokens)`. Evaluates state in $O(1)$ time. 
3. **Dependency-Aware LRU Eviction:** Tracks `child_count` topology. When free memory drops below 5%, the OS bulk-evicts true leaf nodes (`ref_count == 0 && child_count == 0`), cascading upwards.

### Trade-offs
*   **Pros:** Memory consumption maps strictly to generated tokens, eliminating internal fragmentation. Enables zero-compute RAG via shared physical blocks.
*   **Cons:** Introduces address-translation pointer-chasing inside the inner Attention loop, slightly degrading raw single-thread decode compute latency.

---

## 5. Subsystem III: Inference & Scheduler

*Relevant Files: `src/Server_Inference.cpp`*

### Design Problem
Maximizing Arithmetic Intensity (Compute/Memory Bandwidth ratio) on CPU architecture. 

### Chosen Design
1. **Int8 Q8_0 Quantization:** Weights are quantized block-wise (32 weights + 1 FP32 scale) into 36-byte structs to ensure perfect L1 cache-line alignment.
2. **AVX2 Kernels:** Explicit `_mm256_fmadd_ps` intrinsics handle dequantization and accumulation entirely within CPU registers.
3. **Continuous Batching (Sarathi-style):** The orchestrator evaluates the queue at every token iteration. Completed sequences are evicted instantly. Waiting prompts are chunked (e.g., 256 tokens) and injected into the active batch, allowing decode tokens to piggyback on prefill memory fetches.

### Trade-offs
*   **Pros:** Prevents head-of-line blocking. Drastically improves aggregate throughput.
*   **Cons:** Chunking the prefill phase slightly increases the absolute Time-To-First-Token (TTFT) for the new user, in exchange for maintaining flat inter-token latency for existing users.

---

## 6. Networking

*Relevant Files: `src/NitroRPC.hpp`*

### Design Problem
Connecting the Vector DB and Inference Engine without introducing control-plane serialization latency.

### Chosen Design: Custom Binary RPC over POSIX TCP
We bypass HTTP/2 and JSON string-parsing entirely. The protocol transmits 4-byte size headers followed by raw contiguous byte arrays, mapping directly back to `std::vector` allocations in C++.

---

## 7. Alternatives Considered

| Component | Alternative | Why Rejected | Chosen Approach |
| :--- | :--- | :--- | :--- |
| **Networking** | gRPC / Protobuf | Heavy dependency footprint; unnecessary HTTP/2 serialization overhead for local C++ to C++ IPC. | **POSIX TCP Binary Sockets** |
| **File I/O** | `fread()` / Streams | Forces data copy from OS kernel buffer to user space, wasting RAM and latency. | **`mmap()` (Zero-copy)** |
| **Hash Algo** | SHA-256 | Cryptographic overhead; too slow for per-block routing evaluation. | **FNV-1a 64-bit** |
| **Concurrency** | `std::thread` | Requires manual thread-pool implementation and barrier synchronization management. | **OpenMP** |
| **Vector DB** | Multi-Index | Intersecting independent subset/range indices scales poorly for highly selective queries. | **Multiplexed JAG** |

---

## 8. Why Not...?

*   **Why not FAISS or HNSWLib?** Using pre-built libraries abstracts away the memory alignment and graph pruning challenges. The goal was to build systems intuition, not just an application.
*   **Why not vLLM / llama.cpp?** Both are exceptional, production-grade tools. NitroRAG serves as an educational microcosm to understand *why* those systems were built the way they were.
*   **Why not CUDA/GPU?** Hardware availability. Studying memory bandwidth limits on an AVX2 CPU forces a deeper understanding of cache locality without the abstraction of NVIDIA's proprietary compilers.

---

# NitroRAG: Empirical Benchmarks & Profiling

This document outlines the rigorous benchmarking methodology used to evaluate the NitroRAG architecture. All tests were conducted on bare-metal to observe true hardware limits, cache-locality behaviors, and memory fragmentation.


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

We evaluated a `Mixed Filter` (Subset + Range) sweeping from `4.5%` selectivity down to 
`0.002%` selectivity to map the exact failure boundaries of the routing algorithms.

Docs (N) | Sel %    | System   | ef   | Recall   | Server p50     
-----------------------------------------------------------------
45000    | 4.5000%  | FHNSW    | 64   |  79.72% |    1.078 ms
45000    | 4.5000%  | FHNSW    | 128  |  90.60% |    1.547 ms
45000    | 4.5000%  | FHNSW    | 256  |  96.72% |    2.274 ms
45000    | 4.5000%  | FHNSW    | 512  |  99.18% |    3.693 ms
45000    | 4.5000%  | FHNSW    | 1024 |  99.86% |    6.131 ms
45000    | 4.5000%  | FHNSW    | 2048 |  99.96% |   11.295 ms
45000    | 4.5000%  | ACORN    | 64   |  99.72% |   12.520 ms
45000    | 4.5000%  | ACORN    | 128  |  99.98% |   22.189 ms
45000    | 4.5000%  | ACORN    | 256  | 100.00% |   34.158 ms
45000    | 4.5000%  | ACORN    | 512  | 100.00% |   48.740 ms
45000    | 4.5000%  | ACORN    | 1024 | 100.00% |   58.551 ms
45000    | 4.5000%  | ACORN    | 2048 | 100.00% |   94.123 ms
20000    | 2.0000%  | FHNSW    | 64   |  71.14% |    1.079 ms
20000    | 2.0000%  | FHNSW    | 128  |  84.50% |    1.464 ms
20000    | 2.0000%  | FHNSW    | 256  |  93.52% |    2.085 ms
20000    | 2.0000%  | FHNSW    | 512  |  98.10% |    3.454 ms
20000    | 2.0000%  | FHNSW    | 1024 |  99.28% |    6.066 ms
20000    | 2.0000%  | FHNSW    | 2048 |  99.68% |   10.510 ms
20000    | 2.0000%  | ACORN    | 64   |  99.84% |   12.024 ms
20000    | 2.0000%  | ACORN    | 128  | 100.00% |   17.667 ms
20000    | 2.0000%  | ACORN    | 256  | 100.00% |   27.573 ms
20000    | 2.0000%  | ACORN    | 512  | 100.00% |   35.624 ms
20000    | 2.0000%  | ACORN    | 1024 | 100.00% |   50.440 ms
20000    | 2.0000%  | ACORN    | 2048 | 100.00% |   77.419 ms
10000    | 1.0000%  | FHNSW    | 64   |  65.20% |    1.734 ms
10000    | 1.0000%  | FHNSW    | 128  |  80.62% |    1.984 ms
10000    | 1.0000%  | FHNSW    | 256  |  90.84% |    2.471 ms
10000    | 1.0000%  | FHNSW    | 512  |  96.16% |    3.433 ms
10000    | 1.0000%  | FHNSW    | 1024 |  98.16% |    5.670 ms
10000    | 1.0000%  | FHNSW    | 2048 |  98.58% |   11.308 ms
10000    | 1.0000%  | ACORN    | 64   |  99.90% |   13.608 ms
10000    | 1.0000%  | ACORN    | 128  | 100.00% |   20.325 ms
10000    | 1.0000%  | ACORN    | 256  | 100.00% |   32.564 ms
10000    | 1.0000%  | ACORN    | 512  | 100.00% |   44.241 ms
10000    | 1.0000%  | ACORN    | 1024 | 100.00% |   56.464 ms
10000    | 1.0000%  | ACORN    | 2048 | 100.00% |   81.827 ms
5000     | 0.5000%  | FHNSW    | 64   |  63.40% |    1.619 ms
5000     | 0.5000%  | FHNSW    | 128  |  78.74% |    2.850 ms
5000     | 0.5000%  | FHNSW    | 256  |  89.12% |    3.051 ms
5000     | 0.5000%  | FHNSW    | 512  |  94.06% |    4.125 ms
5000     | 0.5000%  | FHNSW    | 1024 |  95.62% |    5.301 ms
5000     | 0.5000%  | FHNSW    | 2048 |  95.72% |    6.557 ms
5000     | 0.5000%  | ACORN    | 64   | 100.00% |   13.156 ms
5000     | 0.5000%  | ACORN    | 128  | 100.00% |   19.246 ms
5000     | 0.5000%  | ACORN    | 256  | 100.00% |   27.745 ms
5000     | 0.5000%  | ACORN    | 512  | 100.00% |   34.567 ms
5000     | 0.5000%  | ACORN    | 1024 | 100.00% |   47.869 ms
5000     | 0.5000%  | ACORN    | 2048 | 100.00% |   58.211 ms
2000     | 0.2000%  | FHNSW    | 64   |  36.90% |    2.642 ms
2000     | 0.2000%  | FHNSW    | 128  |  43.94% |    3.071 ms
2000     | 0.2000%  | FHNSW    | 256  |  48.04% |    3.390 ms
2000     | 0.2000%  | FHNSW    | 512  |  48.94% |    3.625 ms
2000     | 0.2000%  | FHNSW    | 1024 |  48.94% |    3.452 ms
2000     | 0.2000%  | FHNSW    | 2048 |  48.94% |    3.614 ms
2000     | 0.2000%  | ACORN    | 64   | 100.00% |   11.465 ms
2000     | 0.2000%  | ACORN    | 128  | 100.00% |   16.638 ms
2000     | 0.2000%  | ACORN    | 256  | 100.00% |   22.839 ms
2000     | 0.2000%  | ACORN    | 512  | 100.00% |   35.961 ms
2000     | 0.2000%  | ACORN    | 1024 | 100.00% |   38.658 ms
2000     | 0.2000%  | ACORN    | 2048 | 100.00% |   31.022 ms
1000     | 0.1000%  | FHNSW    | 64   |  33.42% |    2.178 ms
1000     | 0.1000%  | FHNSW    | 128  |  37.92% |    2.325 ms
1000     | 0.1000%  | FHNSW    | 256  |  38.84% |    2.330 ms
1000     | 0.1000%  | FHNSW    | 512  |  38.84% |    2.325 ms
1000     | 0.1000%  | FHNSW    | 1024 |  38.84% |    2.331 ms
1000     | 0.1000%  | FHNSW    | 2048 |  38.84% |    2.341 ms
1000     | 0.1000%  | ACORN    | 64   | 100.00% |    9.890 ms
1000     | 0.1000%  | ACORN    | 128  | 100.00% |   15.095 ms
1000     | 0.1000%  | ACORN    | 256  | 100.00% |   23.521 ms
1000     | 0.1000%  | ACORN    | 512  | 100.00% |   25.462 ms
1000     | 0.1000%  | ACORN    | 1024 | 100.00% |   25.016 ms
1000     | 0.1000%  | ACORN    | 2048 | 100.00% |   25.433 ms
500      | 0.0500%  | FHNSW    | 64   |   7.32% |    1.997 ms
500      | 0.0500%  | FHNSW    | 128  |   7.32% |    1.982 ms
500      | 0.0500%  | FHNSW    | 256  |   7.32% |    2.039 ms
500      | 0.0500%  | FHNSW    | 512  |   7.32% |    2.010 ms
500      | 0.0500%  | FHNSW    | 1024 |   7.32% |    2.188 ms
500      | 0.0500%  | FHNSW    | 2048 |   7.32% |    2.179 ms
500      | 0.0500%  | ACORN    | 64   |  99.98% |   13.037 ms
500      | 0.0500%  | ACORN    | 128  | 100.00% |   19.364 ms
500      | 0.0500%  | ACORN    | 256  | 100.00% |   17.193 ms
500      | 0.0500%  | ACORN    | 512  | 100.00% |   17.575 ms
500      | 0.0500%  | ACORN    | 1024 | 100.00% |   17.366 ms
500      | 0.0500%  | ACORN    | 2048 | 100.00% |   16.436 ms
200      | 0.0200%  | FHNSW    | 64   |   3.30% |    1.929 ms
200      | 0.0200%  | FHNSW    | 128  |   3.30% |    1.918 ms
200      | 0.0200%  | FHNSW    | 256  |   3.30% |    1.910 ms
200      | 0.0200%  | FHNSW    | 512  |   3.30% |    1.904 ms
200      | 0.0200%  | FHNSW    | 1024 |   3.30% |    1.900 ms
200      | 0.0200%  | FHNSW    | 2048 |   3.30% |    1.905 ms
200      | 0.0200%  | ACORN    | 64   |  98.36% |    8.916 ms
200      | 0.0200%  | ACORN    | 128  |  98.36% |    9.104 ms
200      | 0.0200%  | ACORN    | 256  |  98.36% |    9.435 ms
200      | 0.0200%  | ACORN    | 512  |  98.36% |    9.036 ms
200      | 0.0200%  | ACORN    | 1024 |  98.36% |    9.021 ms
200      | 0.0200%  | ACORN    | 2048 |  98.36% |    9.083 ms
100      | 0.0100%  | FHNSW    | 64   |   6.84% |    2.591 ms
100      | 0.0100%  | FHNSW    | 128  |   6.84% |    2.442 ms
100      | 0.0100%  | FHNSW    | 256  |   6.84% |    2.431 ms
100      | 0.0100%  | FHNSW    | 512  |   6.84% |    2.829 ms
100      | 0.0100%  | FHNSW    | 1024 |   6.84% |    3.080 ms
100      | 0.0100%  | FHNSW    | 2048 |   6.84% |    2.828 ms
100      | 0.0100%  | ACORN    | 64   |  92.18% |    7.312 ms
100      | 0.0100%  | ACORN    | 128  |  92.18% |    6.834 ms
100      | 0.0100%  | ACORN    | 256  |  92.18% |    7.016 ms
100      | 0.0100%  | ACORN    | 512  |  92.18% |    6.841 ms
100      | 0.0100%  | ACORN    | 1024 |  92.18% |    7.143 ms
100      | 0.0100%  | ACORN    | 2048 |  92.18% |    7.087 ms
50       | 0.0050%  | FHNSW    | 64   |   9.34% |    2.602 ms
50       | 0.0050%  | FHNSW    | 128  |   9.34% |    2.590 ms
50       | 0.0050%  | FHNSW    | 256  |   9.34% |    2.545 ms
50       | 0.0050%  | FHNSW    | 512  |   9.34% |    2.565 ms
50       | 0.0050%  | FHNSW    | 1024 |   9.34% |    2.694 ms
50       | 0.0050%  | FHNSW    | 2048 |   9.34% |    2.802 ms
50       | 0.0050%  | ACORN    | 64   |  81.48% |    5.478 ms
50       | 0.0050%  | ACORN    | 128  |  81.48% |    5.259 ms
50       | 0.0050%  | ACORN    | 256  |  81.48% |    5.205 ms
50       | 0.0050%  | ACORN    | 512  |  81.48% |    5.070 ms
50       | 0.0050%  | ACORN    | 1024 |  81.48% |    5.293 ms
50       | 0.0050%  | ACORN    | 2048 |  81.48% |    5.386 ms
20       | 0.0020%  | FHNSW    | 64   |  15.30% |    2.686 ms
20       | 0.0020%  | FHNSW    | 128  |  15.30% |    2.687 ms
20       | 0.0020%  | FHNSW    | 256  |  15.30% |    2.468 ms
20       | 0.0020%  | FHNSW    | 512  |  15.30% |    2.611 ms
20       | 0.0020%  | FHNSW    | 1024 |  15.30% |    2.479 ms
20       | 0.0020%  | FHNSW    | 2048 |  15.30% |    2.517 ms
20       | 0.0020%  | ACORN    | 64   |  45.44% |    3.490 ms
20       | 0.0020%  | ACORN    | 128  |  45.44% |    3.368 ms
20       | 0.0020%  | ACORN    | 256  |  45.44% |    3.589 ms




-> Build Time: 3814.73s

Docs (N)   | Sel %    | L    | Recall   | Avg (ms) | p50 (ms)
-----------------------------------------------------------------
45000      | 4.500%   | 64   | 35.10  % | 0.447    | 0.423   
45000      | 4.500%   | 128  | 49.98  % | 0.809    | 0.778   
45000      | 4.500%   | 256  | 66.60  % | 1.520    | 1.455   
45000      | 4.500%   | 512  | 81.70  % | 2.920    | 2.851   
45000      | 4.500%   | 1024 | 92.44  % | 5.358    | 5.299   
-----------------------------------------------------------------
20000      | 2.000%   | 64   | 34.64  % | 0.377    | 0.357   
20000      | 2.000%   | 128  | 50.28  % | 0.678    | 0.652   
20000      | 2.000%   | 256  | 67.20  % | 1.319    | 1.243   
20000      | 2.000%   | 512  | 82.36  % | 2.421    | 2.366   
20000      | 2.000%   | 1024 | 94.36  % | 4.894    | 4.466   
-----------------------------------------------------------------
10000      | 1.000%   | 64   | 37.76  % | 0.340    | 0.319   
10000      | 1.000%   | 128  | 54.96  % | 0.605    | 0.575   
10000      | 1.000%   | 256  | 72.20  % | 1.131    | 1.082   
10000      | 1.000%   | 512  | 87.06  % | 2.521    | 2.337   
10000      | 1.000%   | 1024 | 96.22  % | 4.221    | 4.143   
-----------------------------------------------------------------
5000       | 0.500%   | 64   | 42.46  % | 0.309    | 0.289   
5000       | 0.500%   | 128  | 59.02  % | 0.543    | 0.516   
5000       | 0.500%   | 256  | 77.34  % | 1.120    | 1.053   
5000       | 0.500%   | 512  | 90.82  % | 2.056    | 2.023   
5000       | 0.500%   | 1024 | 96.96  % | 3.835    | 3.846   
-----------------------------------------------------------------
2000       | 0.200%   | 64   | 48.66  % | 0.291    | 0.270   
2000       | 0.200%   | 128  | 66.74  % | 0.498    | 0.480   
2000       | 0.200%   | 256  | 83.20  % | 0.931    | 0.922   
2000       | 0.200%   | 512  | 91.40  % | 1.839    | 1.865   
2000       | 0.200%   | 1024 | 92.76  % | 3.045    | 3.571   
-----------------------------------------------------------------
1000       | 0.100%   | 64   | 53.50  % | 0.278    | 0.266   
1000       | 0.100%   | 128  | 70.20  % | 0.486    | 0.484   
1000       | 0.100%   | 256  | 82.44  % | 0.866    | 0.925   
1000       | 0.100%   | 512  | 83.56  % | 1.231    | 1.167   
1000       | 0.100%   | 1024 | 88.98  % | 1.564    | 1.425   
-----------------------------------------------------------------
500        | 0.050%   | 64   | 51.88  % | 0.228    | 0.228   
500        | 0.050%   | 128  | 63.86  % | 0.448    | 0.459   
500        | 0.050%   | 256  | 70.18  % | 0.570    | 0.500   
500        | 0.050%   | 512  | 78.90  % | 0.841    | 0.754   
500        | 0.050%   | 1024 | 95.10  % | 1.733    | 1.695   
-----------------------------------------------------------------
200        | 0.020%   | 64   | 42.16  % | 0.180    | 0.178   
200        | 0.020%   | 128  | 51.66  % | 0.276    | 0.249   
200        | 0.020%   | 256  | 64.68  % | 0.471    | 0.427   
200        | 0.020%   | 512  | 80.54  % | 0.822    | 0.793   
200        | 0.020%   | 1024 | 94.64  % | 1.873    | 1.834   
-----------------------------------------------------------------
100        | 0.010%   | 64   | 36.38  % | 0.151    | 0.132   
100        | 0.010%   | 128  | 47.50  % | 0.252    | 0.233   
100        | 0.010%   | 256  | 62.38  % | 0.425    | 0.406   
100        | 0.010%   | 512  | 77.24  % | 0.831    | 0.811   
100        | 0.010%   | 1024 | 86.02  % | 1.880    | 1.838   
-----------------------------------------------------------------
50         | 0.005%   | 64   | 32.24  % | 0.143    | 0.128   
50         | 0.005%   | 128  | 41.34  % | 0.225    | 0.213   
50         | 0.005%   | 256  | 58.24  % | 0.411    | 0.393   
50         | 0.005%   | 512  | 72.34  % | 0.831    | 0.809   
50         | 0.005%   | 1024 | 78.34  % | 1.919    | 1.863   
-----------------------------------------------------------------
20         | 0.002%   | 64   | 22.48  % | 0.140    | 0.126   
20         | 0.002%   | 128  | 33.50  % | 0.231    | 0.221   
20         | 0.002%   | 256  | 51.78  % | 0.422    | 0.408   
20         | 0.002%   | 512  | 69.12  % | 0.834    | 0.818   
20         | 0.002%   | 1024 | 76.34  % | 1.874    | 1.834   
-----------------------------------------------------------------


To conduct a rigorous ablation study, we cannot test arbitrary filters. I isolated Filter Composition (the types of attributes queried) from Query Selectivity (the size of the valid subset).
To achieve this, there is three Selectivity Tiers with three Composition Types:

# 1.Filter Composition (The Suffixes)

**Categorical (_cat):** Discrete keyword matching. Evaluates the algorithm's ability to navigate isolated sub-graphs. (`e.g., Category == A`).
**Range (_rng):** Continuous numeric boundaries. Evaluates the ability to glide down a smooth spatial gradient. (`e.g., Price >= $100 AND Price <= $200`).
**Mixed (_mix):** Conjunctive heterogeneous filters. The ultimate stress test of graph routing, requiring simultaneous optimization of discrete teleportations and continuous slopes. (`e.g., Category == A AND Price <= $200`).

# 2.Selectivity Tiers (The Prefixes)
Here we utilized Exact Document Targeting. Instead of guessing filter boundaries, we anchored a category, sorted the intersecting continuous variables, and selected the exact bounding values to yield precisely N valid documents.

**Medium (M_):** ~1.0% Selectivity (Exactly 10,000 valid documents).

**Hard (H_):** ~0.1% Selectivity (Exactly 1,000 valid documents).

**Extreme (E_)**: <0.01% Selectivity (≤120 valid documents). This is the "Shatter Zone" where explicit graph edges run out and traditional HNSW graphs physically disconnect.
(Note: In the tables below, the workloads are explicitly labeled with their Target Filter constraints to ensure transparency, e.g., "Key + Range (~0.01%)" corresponds to the E_mix workload).

QDRANT's Benchmarks:

Workload   | Sel %    | System   | ef   | Recall   | Server p50 (ms) | Server p95 (ms)
----------------------------------------------------------------------------------------
M_cat      | 1.009%   | FHNSW    | 64   |  96.24% |         1.158 ms |         1.464 ms
M_cat      | 1.009%   | FHNSW    | 128  |  99.20% |         1.714 ms |         2.136 ms
M_cat      | 1.009%   | FHNSW    | 256  |  99.78% |         2.522 ms |         2.926 ms
M_cat      | 1.009%   | FHNSW    | 512  |  99.98% |         4.146 ms |         4.754 ms
M_cat      | 1.009%   | ACORN    | 64   |  99.80% |        24.443 ms |        30.422 ms
M_cat      | 1.009%   | ACORN    | 128  |  99.94% |        37.630 ms |        57.167 ms
M_cat      | 1.009%   | ACORN    | 256  | 100.00% |        51.591 ms |        68.604 ms
M_cat      | 1.009%   | ACORN    | 512  | 100.00% |        77.523 ms |        88.070 ms
M_rng      | 0.992%   | FHNSW    | 64   |  95.46% |         1.000 ms |         1.229 ms
M_rng      | 0.992%   | FHNSW    | 128  |  98.94% |         1.499 ms |         1.840 ms
M_rng      | 0.992%   | FHNSW    | 256  |  99.86% |         2.191 ms |         2.683 ms
M_rng      | 0.992%   | FHNSW    | 512  |  99.96% |         3.520 ms |         3.928 ms
M_rng      | 0.992%   | ACORN    | 64   |  99.96% |        21.459 ms |        24.208 ms
M_rng      | 0.992%   | ACORN    | 128  | 100.00% |        32.653 ms |        37.593 ms
M_rng      | 0.992%   | ACORN    | 256  | 100.00% |        49.095 ms |        55.659 ms
M_rng      | 0.992%   | ACORN    | 512  | 100.00% |        78.168 ms |        87.376 ms
M_mix      | 0.983%   | FHNSW    | 64   |  63.14% |         1.392 ms |         1.982 ms
M_mix      | 0.983%   | FHNSW    | 128  |  78.28% |         1.935 ms |         2.385 ms
M_mix      | 0.983%   | FHNSW    | 256  |  89.42% |         2.937 ms |         3.330 ms
M_mix      | 0.983%   | FHNSW    | 512  |  95.34% |         4.919 ms |         5.849 ms
M_mix      | 0.983%   | ACORN    | 64   |  99.98% |        26.645 ms |        31.025 ms
M_mix      | 0.983%   | ACORN    | 128  | 100.00% |        38.235 ms |        43.298 ms
M_mix      | 0.983%   | ACORN    | 256  | 100.00% |        54.992 ms |        61.432 ms
M_mix      | 0.983%   | ACORN    | 512  | 100.00% |        87.495 ms |       100.742 ms
H_cat      | 0.102%   | FHNSW    | 64   |  33.36% |         2.479 ms |         3.902 ms
H_cat      | 0.102%   | FHNSW    | 128  |  40.44% |         2.745 ms |         4.209 ms
H_cat      | 0.102%   | FHNSW    | 256  |  45.50% |         3.282 ms |         4.867 ms
H_cat      | 0.102%   | FHNSW    | 512  |  47.06% |         3.766 ms |         5.281 ms
H_cat      | 0.102%   | ACORN    | 64   |  99.98% |        26.841 ms |        30.743 ms
H_cat      | 0.102%   | ACORN    | 128  | 100.00% |        36.434 ms |        40.634 ms
H_cat      | 0.102%   | ACORN    | 256  | 100.00% |        52.285 ms |        58.235 ms
H_cat      | 0.102%   | ACORN    | 512  | 100.00% |        74.105 ms |        81.442 ms
H_rng      | 0.101%   | FHNSW    | 64   |  77.74% |         1.933 ms |         2.452 ms
H_rng      | 0.101%   | FHNSW    | 128  |  87.10% |         2.284 ms |         2.830 ms
H_rng      | 0.101%   | FHNSW    | 256  |  89.96% |         3.075 ms |         3.727 ms
H_rng      | 0.101%   | FHNSW    | 512  |  90.28% |         3.794 ms |         4.432 ms
H_rng      | 0.101%   | ACORN    | 64   | 100.00% |        25.810 ms |        29.499 ms
H_rng      | 0.101%   | ACORN    | 128  | 100.00% |        35.561 ms |        43.005 ms
H_rng      | 0.101%   | ACORN    | 256  | 100.00% |        51.545 ms |        70.431 ms
H_rng      | 0.101%   | ACORN    | 512  | 100.00% |        67.026 ms |        80.660 ms
H_mix      | 0.101%   | FHNSW    | 64   |  55.14% |         2.372 ms |         2.971 ms
H_mix      | 0.101%   | FHNSW    | 128  |  65.14% |         2.833 ms |         3.399 ms
H_mix      | 0.101%   | FHNSW    | 256  |  71.02% |         3.615 ms |         4.132 ms
H_mix      | 0.101%   | FHNSW    | 512  |  72.36% |         3.786 ms |         4.410 ms
H_mix      | 0.101%   | ACORN    | 64   | 100.00% |        27.418 ms |        30.880 ms
H_mix      | 0.101%   | ACORN    | 128  | 100.00% |        39.084 ms |        43.491 ms
H_mix      | 0.101%   | ACORN    | 256  | 100.00% |        55.252 ms |        60.471 ms
H_mix      | 0.101%   | ACORN    | 512  | 100.00% |        68.445 ms |        74.292 ms
E_cat      | 0.012%   | FHNSW    | 64   |   5.28% |         1.676 ms |         2.166 ms
E_cat      | 0.012%   | FHNSW    | 128  |   5.28% |         1.596 ms |         2.168 ms
E_cat      | 0.012%   | FHNSW    | 256  |   5.28% |         1.621 ms |         2.199 ms
E_cat      | 0.012%   | FHNSW    | 512  |   5.28% |         1.690 ms |         2.158 ms
E_cat      | 0.012%   | ACORN    | 64   |  91.74% |        20.224 ms |        22.301 ms
E_cat      | 0.012%   | ACORN    | 128  |  91.74% |        20.355 ms |        22.860 ms
E_cat      | 0.012%   | ACORN    | 256  |  91.74% |        21.885 ms |        23.981 ms
E_cat      | 0.012%   | ACORN    | 512  |  91.74% |        21.670 ms |        24.435 ms
E_rng      | 0.012%   | FHNSW    | 64   |   6.90% |         1.260 ms |         1.884 ms
E_rng      | 0.012%   | FHNSW    | 128  |   6.90% |         1.279 ms |         1.859 ms
E_rng      | 0.012%   | FHNSW    | 256  |   6.90% |         1.280 ms |         1.882 ms
E_rng      | 0.012%   | FHNSW    | 512  |   6.90% |         1.383 ms |         2.054 ms
E_rng      | 0.012%   | ACORN    | 64   |  71.14% |        21.558 ms |        24.602 ms
E_rng      | 0.012%   | ACORN    | 128  |  71.14% |        20.468 ms |        23.843 ms
E_rng      | 0.012%   | ACORN    | 256  |  71.14% |        21.211 ms |        25.267 ms
E_rng      | 0.012%   | ACORN    | 512  |  71.14% |        21.866 ms |        25.340 ms
E_mix      | 0.014%   | FHNSW    | 64   |   2.30% |         1.911 ms |         2.478 ms
E_mix      | 0.014%   | FHNSW    | 128  |   2.30% |         1.770 ms |         2.295 ms
E_mix      | 0.014%   | FHNSW    | 256  |   2.30% |         1.803 ms |         2.227 ms
E_mix      | 0.014%   | FHNSW    | 512  |   2.30% |         1.645 ms |         2.213 ms
E_mix      | 0.014%   | ACORN    | 64   |  76.08% |        25.101 ms |        28.950 ms
E_mix      | 0.014%   | ACORN    | 128  |  76.08% |        25.505 ms |        29.231 ms
E_mix      | 0.014%   | ACORN    | 256  |  76.08% |        25.762 ms |        37.748 ms
E_mix      | 0.014%   | ACORN    | 512  |  76.08% |        26.350 ms |        37.916 ms


Workload        | L    | Recall   | Avg (ms) | p50 (ms) | p95 (ms)
--------------------------------------------------------------------
M_cat           | 64   | 41.10  % | 0.369    | 0.337    | 0.552   
M_cat           | 128  | 58.38  % | 0.604    | 0.577    | 0.721   
M_cat           | 256  | 75.68  % | 1.132    | 1.101    | 1.338   
M_cat           | 512  | 90.12  % | 2.246    | 2.179    | 2.698
M_cat           | 1024 | 97.70  % | 4.411    | 4.336    | 5.026
M_cat           | 2048 | 99.78  % | 8.707    | 8.470    | 10.378   
--------------------------------------------------------------------
M_rng           | 64   | 60.72  % | 0.338    | 0.317    | 0.489   
M_rng           | 128  | 75.04  % | 0.563    | 0.543    | 0.694   
M_rng           | 256  | 87.54  % | 1.130    | 1.090    | 1.428   
M_rng           | 512  | 95.82  % | 2.308    | 2.233    | 2.849   
M_rng           | 1024 | 98.78  % | 4.286    | 4.206    | 4.829
M_rng           | 2048 | 99.82  % | 8.465    | 8.232    | 9.976
--------------------------------------------------------------------
M_mix           | 64   | 38.72  % | 0.441    | 0.382    | 0.806   
M_mix           | 128  | 54.90  % | 0.607    | 0.588    | 0.751   
M_mix           | 256  | 72.52  % | 1.203    | 1.165    | 1.473   
M_mix           | 512  | 87.40  % | 2.268    | 2.200    | 2.736   
M_mix           | 1024 | 96.60  % | 4.358    | 4.265    | 4.997
M_mix           | 2048 | 99.50  % | 8.991    | 8.754    | 11.163
--------------------------------------------------------------------
H_cat           | 64   | 73.34  % | 0.267    | 0.255    | 0.351   
H_cat           | 128  | 91.16  % | 0.473    | 0.458    | 0.571   
H_cat           | 256  | 98.68  % | 0.910    | 0.889    | 1.108   
H_cat           | 512  | 99.92  % | 1.837    | 1.811    | 2.086 
H_cat           | 1024 | 100.00 % | 5.524    | 5.460    | 6.146
H_cat           | 2048 | 100.00 % | 10.587   | 10.471   | 11.789
--------------------------------------------------------------------
H_rng           | 64   | 79.04  % | 0.256    | 0.240    | 0.357   
H_rng           | 128  | 91.04  % | 0.468    | 0.446    | 0.595   
H_rng           | 256  | 97.86  % | 0.953    | 0.917    | 1.154   
H_rng           | 512  | 99.46  % | 1.860    | 1.809    | 2.174 
H_rng           | 1024 | 99.58  % | 4.079    | 3.928    | 5.024
H_rng           | 2048 | 99.74  % | 7.750    | 7.586    | 8.774
--------------------------------------------------------------------
H_mix           | 64   | 47.18  % | 0.311    | 0.288    | 0.463   
H_mix           | 128  | 67.40  % | 0.534    | 0.504    | 0.694   
H_mix           | 256  | 87.62  % | 1.136    | 1.057    | 1.566   
H_mix           | 512  | 97.94  % | 2.367    | 2.105    | 4.108 
H_mix           | 1024 | 100.00 % | 3.930    | 3.826    | 4.534
H_mix           | 2048 | 100.00 % | 8.012    | 7.853    | 9.504
--------------------------------------------------------------------
E_cat           | 64   | 82.24  % | 0.303    | 0.222    | 0.886   
E_cat           | 128  | 92.74  % | 0.714    | 0.584    | 1.525   
E_cat           | 256  | 95.16  % | 1.227    | 1.127    | 1.951   
E_cat           | 512  | 97.46  % | 2.514    | 2.398    | 3.282
E_cat           | 1024 | 99.14  % | 4.421    | 4.419    | 5.289
E_cat           | 2048 | 99.90  % | 8.740    | 8.577    | 10.360
--------------------------------------------------------------------
E_rng           | 64   | 91.24  % | 0.217    | 0.178    | 0.435   
E_rng           | 128  | 94.16  % | 0.383    | 0.340    | 0.658   
E_rng           | 256  | 94.76  % | 0.786    | 0.757    | 0.977   
E_rng           | 512  | 94.76  % | 2.488    | 2.207    | 4.007 
E_rng           | 1024 | 94.76  % | 3.901    | 3.809    | 4.652
E_rng           | 2048 | 94.76  % | 8.071    | 7.885    | 9.358
--------------------------------------------------------------------
E_mix           | 64   | 57.46  % | 0.242    | 0.183    | 0.609   
E_mix           | 128  | 81.70  % | 0.499    | 0.380    | 1.058   
E_mix           | 256  | 94.32  % | 1.181    | 1.002    | 1.977   
E_mix           | 512  | 99.30  % | 1.983    | 1.902    | 2.528
E_mix           | 1024 | 99.30  % | 3.782    | 3.684    | 4.453
E_mix           | 2048 | 100.00 % | 7.703    | 7.559    | 8.743
--------------------------------------------------------------------

**Trade-Off:** Qdrant's Filterable HNSW is faster on easy queries because it traverses a much smaller materialized sub-graph. NitroRAG sacrifices ~1-2ms here by navigating the implicit global graph.

**Observations**:
At high selectivity, explicit categorical sub-graphs are highly efficient we can see that Filterable HNSW is performing better than NitroRAG at high selectivities

As selectivity tightens, Qdrant FHNSW physically disconnects (recall drops to 3.3%). ACORN bridges the gap, but the 2-hop math costs 9ms to 74ms. NitroRAG's latency actually drops to 1.8ms because the penalty instantly short-circuits invalid nodes, preventing unnecessary AVX2 math.


When selectivity reaches extremely low below than `(0.02% ~ 200 documents)` ACORN hits a structural bottleneck. Expanding the queue (ef) yields 0 additional documents because the 2-hop boundary is a physical dead end. NitroRAG's multi-lane gradient allows the search to seamlessly transition between Vector bridges and Category highways, finding the exact intersection in 1.8 milliseconds.

## 2. Memory Scaling & Fragmentation (PagedAttention)

**Purpose:** Observe memory exhaustion boundaries for 4096-context length models under concurrent load.
**Methodology:** Compare theoretical static allocation (reserving `max_seq_len` arrays) against physical block allocation via the Paged Memory OS.

| Users | Naive Alloc (MB) | Paged Used (MB) | Paged Alloc (MB) | Fragmentation |
|-------|-----------------:|----------------:|-----------------:|--------------:|
| 1     | 288.00           | 7.03            | 7.88             | 0.84          |
| 4     | 1152.00          | 30.23           | 32.62            | 2.39          |
| 16    | 4608.00          | 154.69          | 163.12           | 8.44          |
| 32    | OOM (>8GB)       | 399.38          | 416.25           | 16.88         |
| 64    | OOM (>8GB)       | 1158.75         | 1192.50          | 33.75         |

*Interpretation: Static allocation scales linearly with context window limits, exhausting system memory rapidly. Paged allocation scales sub-linearly with actual tokens generated. Fragmentation remains mathematically bound to a maximum of 15 tokens per sequence.*

---

## 3. OpenMP Thread Scaling (The Memory Wall)

**Purpose:** Observe physical vs. logical core saturation during Decode (GEMV) workloads.

| Threads | Decode Tokens/sec |
|---------|------------------:|
| 1       | 71.56             |
| 2       | 116.18            |
| 4       | 135.28            |
| 8       | 149.41            |
| 10      | 154.75            |
| 12      | 150.14            |
| 14      | 32.17             |
| 16      | 26.22             |

*Interpretation: Throughput scales linearly up to four threads, saturating the physical P-Cores. Additional threads provide diminishing returns due to memory bandwidth saturation. The substantial performance regression observed beyond 12 threads is due to OS context switching and E-Core barrier synchronization overhead (Hardware Oversubscription).*

---

## 4. Radix Prefix Cache Effectiveness

**Purpose:** Evaluate RAG context processing latency on highly shared enterprise documents.

| Status     | Prefill Latency (ms) | Peak RAM Used (MB) |
|------------|---------------------:|-------------------:|
| Cache Miss | 730.3662970000       | 18.00              |
| Cache Hit  | 0.0045660000         | 18.00              |

*Interpretation: Mapping logical page tables to existing physical blocks via FNV-1a hashing provides a near instantaneous (~4µs) cache hit, bypassing GEMM arithmetic entirely and facilitating O(1) prompt processing for shared contexts.*

---

## 5. Continuous Batching Throughput

**Purpose:** Evaluate the iteration-level scheduler's ability to maximize arithmetic intensity.

In below benchmarks *TTFT* represents *Avg Time-To-First-Token (TTFT)*

| Concurrent Users | Aggregate Throughput (tok/s) | Avg TTFT (ms) |
|------------------|-----------------------------:|--------------:|
| 1                | 22.30                        | 735.52        |
| 4                | 49.79                        | 1258.45       |
| 8                | 130.69                       | 767.35        |
| 16               | 167.96                       | 1068.71       |
| 32               | 169.14                       | 1557.10       |

*Interpretation: By injecting chunked prefills into the active decode batch, the scheduler prevents queue head-of-line blocking. The system achieves a nearly 8x increase in aggregate throughput while keeping TTFT stable under moderate load, only climbing as the hardware reaches maximum FLOP saturation at 32 users.*

### ⚠️ Threats to Validity
*   **Scale:** Benchmarks were performed on a 110M parameter model. Memory bandwidth characteristics will shift significantly on 7B+ parameter models.
*   **Topology:** OpenMP thread scaling is highly specific to the hybrid P-Core/E-Core architecture of the test machine.
*   **Single Node:** All microservices were tested over `localhost`. Physical network latency was not modeled.

---

## 10. Lessons Learned & Mistakes

1. **Lexicographical Gradient Plateaus:** Initially, I attempted to route queries using a strict tuple `MAX(Subset_Tier, Range_Tier)`. This shattered the graph, as local improvements in a single dimension were hidden. Transitioning to a Z-Score normalized sum provided the necessary gradient.
2. **OpenMP Thread Explosion:** Placing `#pragma omp` strictly inside inner attention loops caused catastrophic synchronization overhead. I learned to utilize `collapse(2)` on outer batch/head loops to amortize thread spin-up costs.
3. **The Empty Graph Cold-Start:** Initializing Vamana with 0 edges (per the original pseudocode) created isolated cliques during early insertion, permanently destroying long-range highways. I implemented a label-aware randomized initialization to bootstrap connectivity.

---

## 11. Future Research

*   **Product Quantization (PQ):** Investigating the compression of the Vamana graph to 16-byte sub-spaces, allowing massive graphs to remain resident in RAM.
*   **Direct I/O Reranking:** Implementing `pread()` system calls to fetch uncompressed Float32 vectors directly from NVMe SSDs to mitigate PQ accuracy loss.
*   **Speculative Decoding:** Implementing a draft-model continuous batching loop to accelerate single-user token generation.

---

## 12. Appendix: Memory Layouts

**Int8 Q8_0 Block Alignment**

```cpp
const int Q_BLOCK_SIZE = 32;
// 36 bytes per block. 
// Guarantees scale factor is pulled into L1 cache identically with the 32 weights.
struct BlockQ8_0 {
    float scale;
    int8_t weights[Q_BLOCK_SIZE];
};
```

**Paged KV Block Topology**
```cpp
struct KVBlock {
    int physical_id;
    int num_tokens; 
    int ref_count;    // For Prefix Sharing

    // Topology Tracking (For O(1) Eviction)
    int parent_id;    
    int child_count;  

    float* k_ptr; 
    float* v_ptr;
};
```

***
