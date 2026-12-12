#include <iostream>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
#include <queue>
#include <chrono>
#include <random>
#include <fstream>
#include <sys/mman.h>
#include <cstring>
#include <sys/stat.h>
#include <atomic> 
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>
#include <omp.h>
#include <iomanip>
#include <numeric>

using namespace std;

constexpr int round_up_32(int x) { return ((x + 31) / 32) * 32; }
constexpr int round_up_8(int x)  { return ((x + 7) / 8) * 8; }
constexpr size_t node_alignment(int dims, int deg, int cats) {
    return ((size_t)round_up_8(cats) * 4 + (size_t)round_up_32(dims) + 16 + (size_t)deg * 4 <= 512) ? 512 : 64;
}

inline void* alloc_hugepage_buffer(size_t bytes) {
    size_t aligned_bytes = ((bytes + 4095) / 4096) * 4096;
    void* ptr = mmap(nullptr, aligned_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) { cerr << "MMAP failed for " << bytes << " bytes!" << endl; exit(1); }
#ifdef MADV_HUGEPAGE
    madvise(ptr, aligned_bytes, MADV_HUGEPAGE);
#endif
    return ptr;
}

inline void free_hugepage_buffer(void* ptr, size_t bytes) {
    if (!ptr) return;
    size_t aligned_bytes = ((bytes + 4095) / 4096) * 4096;
    munmap(ptr, aligned_bytes);
}


struct alignas(64) Nitro_IndexHeader {
    size_t num_nodes;
    int max_degree;
    int dimensions;
    int global_medoid_id;
    float global_sigma_subset;
    float global_sigma_price;
    float inv_sigma_subset;
    float inv_sigma_price;
    int b_rng;
    int b_cat;
    int b_jnt;
};

template<int n_DIMS = 96, int max_degree = 92, int n_CATS = 7>
struct alignas(node_alignment(n_DIMS, max_degree, n_CATS)) Nitro_SQ8_Node {
    static constexpr int PADDED_CATS = round_up_8(n_CATS);
    static constexpr int PADDED_DIMS = round_up_32(n_DIMS);

    alignas(32) int32_t categories[PADDED_CATS];
    alignas(32) uint8_t sq8_vec[PADDED_DIMS];
    float price;
    int32_t num_neighbours;
    float x_sq_norm;
    float inv_sq8_scale;
    int32_t neighbours[max_degree];
};

template<int PADDED_DIMS>
struct alignas(64) SQ8VecEntry {
    alignas(32) uint8_t sq8_vec[PADDED_DIMS];
    float x_sq_norm;
    float inv_sq8_scale;
    float sqrt_norm;
};

struct alignas(16) FastMeta16 {
    float price;
    uint8_t cats[12];
};

struct NitroCandidate {
    float penalty;
    float v_dist;
    int id;
    
    bool operator<(const NitroCandidate& other) const {
        bool v1 = (penalty == 0.0f), v2 = (other.penalty == 0.0f);
        if (v1 != v2) return v1;
        if (!v1 && std::abs(penalty - other.penalty) > 1e-2f) return penalty < other.penalty;
        return v_dist < other.v_dist;
    }
    bool operator>(const NitroCandidate& other) const {
        bool v1 = (penalty == 0.0f), v2 = (other.penalty == 0.0f);
        if (v1 != v2) return v2;
        if (!v1 && std::abs(penalty - other.penalty) > 1e-2f) return penalty > other.penalty;
        return v_dist > other.v_dist;
    }
};

struct VisitedBitset {
    vector<uint64_t> bits;
    explicit VisitedBitset(size_t n) : bits((n + 63) / 64, 0ULL) {}
    inline void clear() { memset(bits.data(), 0, bits.size() * sizeof(uint64_t)); }
    inline bool test_and_set(int id) {
        size_t w = (size_t)id >> 6;
        uint64_t mask = 1ULL << (id & 63);
        uint64_t cur = bits[w];
        if (cur & mask) return true;
        bits[w] = cur | mask;
        return false;
    }
    inline void prefetch(int id) const {
        __builtin_prefetch(&bits[(size_t)id >> 6], 0, 1);
    }
    inline void clear_sparse(const vector<int>& touched) {
        for (int id : touched) bits[(size_t)id >> 6] = 0ULL;
    }
};

// Lossless Opt 2: Flat L1-Resident Sorted SearchPool (replaces both min_heap & top_L!)
struct PoolItem {
    float penalty;
    float v_dist;
    uint32_t id_flag; // bit 31 = expanded flag, bits 0..30 = node id
    inline int id() const { return (int)(id_flag & 0x7FFFFFFFU); }
    inline bool is_expanded() const { return (id_flag & 0x80000000U) != 0; }
    inline void mark_expanded() { id_flag |= 0x80000000U; }
};

struct FlatSearchPool {
    vector<PoolItem> data;
    int size = 0;
    int capacity = 0;
    int first_unexpanded = 0;
    
    void init(int L) {
        capacity = L;
        if ((int)data.size() < L + 1) data.resize(L + 1);
        size = 0;
        first_unexpanded = 0;
    }
    inline void clear() { size = 0; first_unexpanded = 0; }
    inline float worst_vdist() const { return data[size - 1].v_dist; }
    inline float worst_penalty() const { return data[size - 1].penalty; }
    
    inline void insert_valid(int id, float dv) {
        if (size == capacity && dv >= data[size - 1].v_dist) return;
        int lo = 0, hi = size;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (data[mid].v_dist <= dv) lo = mid + 1;
            else hi = mid;
        }
        int move_end = (size < capacity) ? size : (capacity - 1);
        if (move_end > lo) {
            memmove(&data[lo + 1], &data[lo], (size_t)(move_end - lo) * sizeof(PoolItem));
        }
        data[lo] = {0.0f, dv, (uint32_t)id};
        if (size < capacity) size++;
        if (lo < first_unexpanded) first_unexpanded = lo;
    }
    
    // Insertion for Phase 1 (penalty > 0 -> pure penalty sort with v_dist = 0.0f!)
    inline void insert_penalty(int id, float pen) {
        if (size == capacity && pen >= data[size - 1].penalty) return;
        int lo = 0, hi = size;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (data[mid].penalty <= pen) lo = mid + 1;
            else hi = mid;
        }
        int move_end = (size < capacity) ? size : (capacity - 1);
        if (move_end > lo) {
            memmove(&data[lo + 1], &data[lo], (size_t)(move_end - lo) * sizeof(PoolItem));
        }
        data[lo] = {pen, 0.0f, (uint32_t)id};
        if (size < capacity) size++;
        if (lo < first_unexpanded) first_unexpanded = lo;
    }
    
    inline int next_unexpanded_idx() {
        while (first_unexpanded < size && data[first_unexpanded].is_expanded()) first_unexpanded++;
        return (first_unexpanded < size) ? first_unexpanded : -1;
    }
    inline bool can_win_pool(float pen, float dv_lb) const {
        if (size < capacity) return true;
        const auto& w = data[size - 1];
        if (w.penalty == 0.0f) return (pen == 0.0f && dv_lb < w.v_dist);
        if (pen == 0.0f) return true;
        if (pen < w.penalty - 1e-2f) return true;
        return (std::abs(pen - w.penalty) <= 1e-2f && dv_lb < w.v_dist);
    }
    
    inline void insert_lex(int id, float pen, float dv) {
        if (!can_win_pool(pen, dv)) return;
        int lo = 0, hi = size;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            const auto& m = data[mid];
            bool m_better = false;
            bool v1 = (m.penalty == 0.0f), v2 = (pen == 0.0f);
            if (v1 != v2) m_better = v1;
            else if (!v1 && std::abs(m.penalty - pen) > 1e-2f) m_better = (m.penalty < pen);
            else m_better = (m.v_dist <= dv);
            if (m_better) lo = mid + 1; else hi = mid;
        }
        int move_end = (size < capacity) ? size : (capacity - 1);
        if (move_end > lo) memmove(&data[lo + 1], &data[lo], (size_t)(move_end - lo) * sizeof(PoolItem));
        data[lo] = {pen, dv, (uint32_t)id};
        if (size < capacity) size++;
        if (lo < first_unexpanded) first_unexpanded = lo;
    }
};

struct alignas(64) PaddedLock { omp_lock_t lock; };

template <class T, class Container = std::vector<T>, class Compare = std::less<typename Container::value_type>>
class FastQueue : public std::priority_queue<T, Container, Compare> {
    public:
    void clear() { this->c.clear(); }
    void reserve(size_t n) { this->c.reserve(n); }
};

// Does this node valid to be in top_L
template <typename QueueType>
inline bool can_win(float cand_pen, float cand_vdist_lb, const QueueType& q, int L_max) {
    if ((int)q.size() < L_max) return true;
    const auto& worst = q.top();
    if (worst.penalty == 0.0f) {
        if (cand_pen > 0.0f) return false;
        return cand_vdist_lb < worst.v_dist;
    }
    if (cand_pen == 0.0f) return true;
    if (cand_pen < worst.penalty - 1e-2f) return true;
    if (std::abs(cand_pen - worst.penalty) <= 1e-2f && cand_vdist_lb < worst.v_dist) return true;
    return false;
}

struct NodeThresholds {
    float t_rng_1,  t_cat_1,  t_jnt_1;
    float t_rng_10, t_cat_10, t_jnt_10;
};

struct BuildWorkspace {
    VisitedBitset vis;
    FlatSearchPool pools[9];
    vector<int> all_visited;
    
    explicit BuildWorkspace(size_t n) : vis(n) {
        all_visited.reserve(2048);
    }
    void reset(int L_q, int num_q) {
        vis.clear_sparse(all_visited);
        all_visited.clear();
        for (int q = 0; q < num_q; q++) pools[q].init(L_q);
    }
};
struct PruneScratch {
    struct CM { int id; float v_dist, d_rng, d_cat, d_jnt; };
    vector<int> cand_set;
    vector<CM> cmeta;
    vector<int> V_prime;
    vector<NitroCandidate> b_cands;
    vector<int> cur_nb, ac_buf;

    PruneScratch() {
        cand_set.reserve(2048); cmeta.reserve(2048);
        V_prime.reserve(128);   b_cands.reserve(2048);
        cur_nb.reserve(128);    ac_buf.reserve(64);
    }
};
struct EngineConfig {
    string dataset_name       = "Sweep_1M";
    string index_file         = "nitro_20_32_40.bin";
    string base_vecs          = "../cpp_base_vectors.bin";
    string base_cats          = "../cpp_base_payloads.bin";
    string base_prices        = "../cpp_base_prices.bin";
    string query_vecs         = "../cpp_mixed_queries.bin";
    string sweep_dir          = "../";
    size_t num_vectors        = 1000000;
    int dims                  = 96;
    int num_cats              = 7;
    int spatial_degree        = 64;
    int b_rng                 = 20;
    int b_cat                 = 32;
    int b_jnt                 = 40;
    int scan_threshold        = 20000;
    bool use_three_thresholds = false;
    float alpha_build         = 1.2f;
    vector<double> sweep_fracs = {
        1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1,
        0.05, 0.045, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001, 0.00005, 0.00002
    };
    vector<int> L_values = {64, 128, 256, 512, 1024, 2048};
};

double get_process_rss_mb() {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return 0.0;
    char line[256]; long rss_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) { sscanf(line + 6, "%ld", &rss_kb); break; }
    }
    fclose(f);
    return (double)rss_kb / 1024.0;
}

double get_percentile(vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    vector<double> copy = v; sort(copy.begin(), copy.end());
    return copy[min((int)(p * copy.size()), (int)copy.size() - 1)];
}

auto safe_fread = [](void* ptr, size_t size, size_t count, FILE* stream, const string& name) {
    if (!stream || fread(ptr, size, count, stream) != count) { cerr << "Error reading " << name << endl; exit(1); }
};

template<int n_DIMS = 96, int max_degree = 92, int n_CATS = 7>
class NitroRAG_ThresholdJAG {
public:
    static constexpr int PADDED_DIMS = round_up_32(n_DIMS);
    static constexpr int PADDED_CATS = round_up_8(n_CATS);
    static constexpr int LOCK_MASK   = 65535;
    using NodeType   = Nitro_SQ8_Node<n_DIMS, max_degree, n_CATS>;
    using SQ8VecType = SQ8VecEntry<PADDED_DIMS>;

private:
    int fd, exact_fd;
    size_t total_filesize, exact_filesize;
    void* mapped_data;
    EngineConfig cfg;

public:
    Nitro_IndexHeader* header;
    NodeType* nodes;
    float* exact_fp32_vectors;
    bool is_loaded;

    int SPATIAL_R;
    int max_cat_cardinality;
    bool use_packed_u8_meta;
    int32_t    *spatial_helper, *helper_degrees;
    FastMeta16 *fast_meta;
    SQ8VecType *sq8_vecs;  
    int16_t    *fast_cats16;
    vector<NodeThresholds> node_thresh;

    vector<vector<vector<int>>> dynamic_vantage_points;
    vector<vector<int>> range_bucket_vantage_points;
    vector<int> global_vantage_points;
    vector<vector<int32_t>> category_doc_counts;
    vector<vector<vector<pair<float, int>>>> inverted_lists;
    vector<pair<float, int>> sorted_prices;
       vector<uint8_t> price_bucket;


    //Calculating dot product of two quantized vectors
    inline float sq8_dot_avx2(const uint8_t* __restrict__ db_u8, const int8_t* __restrict__ q_s8, float q_corr) const {
        __m256i sum = _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi16(1);
        for (int i = 0; i < PADDED_DIMS; i += 32) {
            __m256i v_db = _mm256_loadu_si256((const __m256i*)&db_u8[i]);
            __m256i v_q  = _mm256_loadu_si256((const __m256i*)&q_s8[i]);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(v_db, v_q), one));
        }
        alignas(32) int32_t tmp[8];
        _mm256_store_si256((__m256i*)tmp, sum);
        return (float)(tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7]) - q_corr;
    }

    inline void sq8_dot_4x_avx2(
        const uint8_t* __restrict__ d0, const uint8_t* __restrict__ d1,
        const uint8_t* __restrict__ d2, const uint8_t* __restrict__ d3,
        const int8_t*  __restrict__ q_s8, float q_corr, float out[4]) const
    {
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        const __m256i one = _mm256_set1_epi16(1);

        for (int i = 0; i < PADDED_DIMS; i += 32) {
            __m256i vq = _mm256_loadu_si256((const __m256i*)&q_s8[i]);
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)&d0[i]), vq), one));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)&d1[i]), vq), one));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)&d2[i]), vq), one));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)&d3[i]), vq), one));
        }

        __m256i s01   = _mm256_hadd_epi32(s0, s1);
        __m256i s23   = _mm256_hadd_epi32(s2, s3);
        __m256i s0123 = _mm256_hadd_epi32(s01, s23);
        __m128i tot4  = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
        __m128  flt4  = _mm_sub_ps(_mm_cvtepi32_ps(tot4), _mm_set1_ps(q_corr));
        _mm_storeu_ps(out, flt4);
    }

    inline float exact_dot(const float* __restrict__ a, const float* __restrict__ b) const {
        __m256 sum = _mm256_setzero_ps();
        constexpr int VEC_END = (n_DIMS / 8) * 8;
        for (int i = 0; i < VEC_END; i += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(&a[i]), _mm256_loadu_ps(&b[i]), sum);
        alignas(32) float temp[8];
        _mm256_store_ps(temp, sum);
        float total = temp[0]+temp[1]+temp[2]+temp[3]+temp[4]+temp[5]+temp[6]+temp[7];
        if constexpr (n_DIMS > VEC_END) for (int i = VEC_END; i < n_DIMS; i++) total += a[i] * b[i];
        return total;
    }

    //calculate category mismatches or same as hamming distance for these categorical bitmaps
    inline float dist_A_cat_fast(int u, int v) const {
        int mismatch = 0;
        if (use_packed_u8_meta) {
            const uint8_t* cu = fast_meta[u].cats;
            const uint8_t* cv = fast_meta[v].cats;
            for (int s = 0; s < n_CATS; s++) mismatch += (cu[s] != cv[s]);
        } else {
            const int16_t* cu = &fast_cats16[(size_t)u * PADDED_CATS];
            const int16_t* cv = &fast_cats16[(size_t)v * PADDED_CATS];
            for (int s = 0; s < n_CATS; s++) mismatch += (cu[s] != cv[s]);
        }
        return (float)mismatch;
    }

    // calculate range difference
    inline float dist_A_rng_fast(int u, int v) const {
        return std::abs(fast_meta[u].price - fast_meta[v].price);
    }


    // Once Valid node found (i.e penlaty == 0) prune all invalid nodes (penalty > 0)
    inline bool passes_valid_fast(int doc_id, bool has_cat, int active_slot, int active_cat, bool multi_cat,
                                  const int32_t* q_cats, bool has_rng, float rng_min, float rng_max) const {
        

        const FastMeta16& fm = fast_meta[doc_id];
        if (has_rng && (fm.price < rng_min || fm.price > rng_max)) return false;
        if (has_cat) {
            if (use_packed_u8_meta) {
                //active slot is most selective category (just optimization)
                if (fm.cats[active_slot] != (uint8_t)active_cat) return false;
                if (multi_cat) {
                    for (int s = 0; s < n_CATS; s++) if (q_cats[s] >= 0 && fm.cats[s] != (uint8_t)q_cats[s]) return false;
                }
            } else {
                const int16_t* c_ptr = &fast_cats16[(size_t)doc_id * PADDED_CATS];
                if (c_ptr[active_slot] != (int16_t)active_cat) return false;
                if (multi_cat) {
                    for (int s = 0; s < n_CATS; s++) if (q_cats[s] >= 0 && c_ptr[s] != (int16_t)q_cats[s]) return false;
                }
            }
        }
        return true;
    }

    inline float dist_F_fast(int doc_id, bool has_cat, int active_slot, int active_cat, bool multi_cat,
                             const int32_t* q_cats, bool has_rng, float rng_min, float rng_max) const {
        const FastMeta16& fm = fast_meta[doc_id];
        float pen = 0.0f;
        if (has_rng) {
            if (fm.price < rng_min)      pen += (rng_min - fm.price) * header->inv_sigma_price;
            else if (fm.price > rng_max) pen += (fm.price - rng_max) * header->inv_sigma_price;
        }
        if (has_cat) {
            if (!multi_cat) {
                bool match = use_packed_u8_meta ? (fm.cats[active_slot] == (uint8_t)active_cat)
                                                : (fast_cats16[(size_t)doc_id * PADDED_CATS + active_slot] == (int16_t)active_cat);
                if (!match) pen += header->inv_sigma_subset;
            } else {
                int mismatch = 0;
                if (use_packed_u8_meta) {
                    for (int s = 0; s < n_CATS; s++) if (q_cats[s] >= 0 && fm.cats[s] != (uint8_t)q_cats[s]) mismatch++;
                } else {
                    const int16_t* c_ptr = &fast_cats16[(size_t)doc_id * PADDED_CATS];
                    for (int s = 0; s < n_CATS; s++) if (q_cats[s] >= 0 && c_ptr[s] != (int16_t)q_cats[s]) mismatch++;
                }
                pen += (float)mismatch * header->inv_sigma_subset;
            }
        }
        return pen;
    }

    inline void quantize_vec_sq8(const float* __restrict__ q_vec, int8_t* __restrict__ q_sq8, float& q_sq_norm, float& q_inv_scale, float& q_corr) const {
        float q_max = 0.0f; q_sq_norm = 0.0f;
        for (int d = 0; d < n_DIMS; d++) { if (std::abs(q_vec[d]) > q_max) q_max = std::abs(q_vec[d]); q_sq_norm += q_vec[d] * q_vec[d]; }
        float q_scale = (q_max < 1e-6f) ? 1.0f : (63.0f / q_max);
        q_inv_scale = 1.0f / q_scale;
        int32_t q_sum = 0;
        for (int d = 0; d < n_DIMS; d++) {
            q_sq8[d] = (int8_t)std::round(std::max(-63.0f, std::min(63.0f, q_vec[d] * q_scale)));
            q_sum += q_sq8[d];
        }
        for (int d = n_DIMS; d < PADDED_DIMS; d++) q_sq8[d] = 0;
        q_corr = 63.0f * q_sum;
    }

    inline void unpack_node_sq8(int node_id, int8_t* __restrict__ out_s8, float& out_corr, float& out_inv_scale) const {
        int32_t sum = 0;
        const uint8_t* src = sq8_vecs[node_id].sq8_vec;
        for (int d = 0; d < n_DIMS; d++) { out_s8[d] = (int8_t)((int)src[d] - 63); sum += out_s8[d]; }
        for (int d = n_DIMS; d < PADDED_DIMS; d++) out_s8[d] = 0;
        out_corr = 63.0f * sum;
        out_inv_scale = sq8_vecs[node_id].inv_sq8_scale;
    }

    void populate_soa_sq8_array() {
        size_t n = header->num_nodes;
        #pragma omp parallel for schedule(static, 4096)
        for (size_t i = 0; i < n; i++) {
            memcpy(sq8_vecs[i].sq8_vec, nodes[i].sq8_vec, PADDED_DIMS);
            sq8_vecs[i].x_sq_norm     = nodes[i].x_sq_norm;
            sq8_vecs[i].inv_sq8_scale = nodes[i].inv_sq8_scale;
            sq8_vecs[i].sqrt_norm     = sqrtf(std::max(0.0f, nodes[i].x_sq_norm));
        }
    }

    void sq8_preprocessing() {
        size_t n = header->num_nodes;
        #pragma omp parallel for schedule(static, 2048)
        for (size_t i = 0; i < n; i++) {
            const float* xr = &exact_fp32_vectors[i * n_DIMS];
            float ma = 0.0f, xn = 0.0f;
            for (int d = 0; d < n_DIMS; d++) { if (std::abs(xr[d]) > ma) ma = std::abs(xr[d]); xn += xr[d] * xr[d]; }
            float sc = (ma < 1e-6f) ? 1.0f : (63.0f / ma);
            nodes[i].inv_sq8_scale = 1.0f / sc;
            nodes[i].x_sq_norm = xn;
            for (int d = 0; d < n_DIMS; d++) nodes[i].sq8_vec[d] = (uint8_t)std::round(std::max(-63.0f, std::min(63.0f, xr[d] * sc)) + 63.0f);
            for (int d = n_DIMS; d < PADDED_DIMS; d++) nodes[i].sq8_vec[d] = 63;
        }
        populate_soa_sq8_array();
    }

    void compute_global_statistics() {
        size_t n = header->num_nodes;
        double sum_c = 0, sq_c = 0, sum_p = 0, sq_p = 0;
        mt19937 rng(42); uniform_int_distribution<size_t> dist(0, n - 1);
        for (int i = 0; i < 50000; i++) {
            size_t a = dist(rng), b = dist(rng);
            double dc = 0; for (int j = 0; j < n_CATS; j++) if (nodes[a].categories[j] != nodes[b].categories[j]) dc += 1.0;
            sum_c += dc; sq_c += dc * dc;
            double dp = std::abs(nodes[a].price - nodes[b].price);
            sum_p += dp; sq_p += dp * dp;
        }
        header->global_sigma_subset = std::max(1e-6f, (float)sqrt(max(0.0, sq_c / 50000.0 - pow(sum_c / 50000.0, 2))));
        header->global_sigma_price  = std::max(1e-6f, (float)sqrt(max(0.0, sq_p / 50000.0 - pow(sum_p / 50000.0, 2))));
        header->inv_sigma_subset = 1.0f / header->global_sigma_subset;
        header->inv_sigma_price  = 1.0f / header->global_sigma_price;
    }

    void compute_per_node_thresholds_500_sample() {
        size_t n = header->num_nodes;
        constexpr int SAMPLE_K = 500, IDX_1 = 5, IDX_10 = 50;
        node_thresh.resize(n);
        #pragma omp parallel
        {
            mt19937 rng(1337 + omp_get_thread_num() * 9973);
            uniform_int_distribution<int> rdist(0, (int)n - 1);
            float buf_rng[SAMPLE_K], buf_cat[SAMPLE_K], buf_jnt[SAMPLE_K];
            #pragma omp for schedule(static, 1024)
            for (size_t p = 0; p < n; p++) {
                for (int s = 0; s < SAMPLE_K; s++) {
                    int v = rdist(rng);
                    float dr = dist_A_rng_fast((int)p, v), dc = dist_A_cat_fast((int)p, v);
                    buf_rng[s] = dr; buf_cat[s] = dc;
                    buf_jnt[s] = dc * header->inv_sigma_subset + dr * header->inv_sigma_price;
                }
                std::nth_element(buf_rng, buf_rng + IDX_1, buf_rng + SAMPLE_K); node_thresh[p].t_rng_1 = buf_rng[IDX_1];
                std::nth_element(buf_rng + IDX_1 + 1, buf_rng + IDX_10, buf_rng + SAMPLE_K); node_thresh[p].t_rng_10 = buf_rng[IDX_10];
                std::nth_element(buf_cat, buf_cat + IDX_1, buf_cat + SAMPLE_K); node_thresh[p].t_cat_1 = buf_cat[IDX_1];
                std::nth_element(buf_cat + IDX_1 + 1, buf_cat + IDX_10, buf_cat + SAMPLE_K); node_thresh[p].t_cat_10 = buf_cat[IDX_10];
                std::nth_element(buf_jnt, buf_jnt + IDX_1, buf_jnt + SAMPLE_K); node_thresh[p].t_jnt_1 = buf_jnt[IDX_1];
                std::nth_element(buf_jnt + IDX_1 + 1, buf_jnt + IDX_10, buf_jnt + SAMPLE_K); node_thresh[p].t_jnt_10 = buf_jnt[IDX_10];
            }
        }
    }

    vector<int> spatial_robust_prune_sq8(int p, vector<int>& cands, float alpha, int R) {
        sort(cands.begin(), cands.end()); cands.erase(unique(cands.begin(), cands.end()), cands.end());
        alignas(32) int8_t p_s8[PADDED_DIMS], v_s8[PADDED_DIMS];
        float p_corr = 0, p_inv = 0; unpack_node_sq8(p, p_s8, p_corr, p_inv);
        float p_norm = sq8_vecs[p].x_sq_norm;
        vector<pair<float, int>> dists; dists.reserve(cands.size());
        for (int cand : cands) {
            if (cand < 0 || (size_t)cand >= header->num_nodes || cand == p) continue;
            float rd = sq8_dot_avx2(sq8_vecs[cand].sq8_vec, p_s8, p_corr);
            dists.push_back({std::max(0.0f, p_norm + sq8_vecs[cand].x_sq_norm - 2.0f * rd * p_inv * sq8_vecs[cand].inv_sq8_scale), cand});
        }
        sort(dists.begin(), dists.end());
        vector<int> result; result.reserve(R);
        for (auto& [d_to_p, v] : dists) {
            if ((int)result.size() == R) break;
            bool keep = true;
            float v_corr = 0, v_inv = 0; unpack_node_sq8(v, v_s8, v_corr, v_inv);
            float v_norm = sq8_vecs[v].x_sq_norm;
            for (int ex : result) {
                float rd = sq8_dot_avx2(sq8_vecs[ex].sq8_vec, v_s8, v_corr);
                if (alpha * std::max(0.0f, sq8_vecs[ex].x_sq_norm + v_norm - 2.0f * rd * v_inv * sq8_vecs[ex].inv_sq8_scale) <= d_to_p) { keep = false; break; }
            }
            if (keep) result.push_back(v);
        }
        return result;
    }

    void build_spatial_helper_graph() {
        size_t n = header->num_nodes;
        cout << "\n[Graph 1: Spatial Helper] Building " << SPATIAL_R << "-degree pure spatial Vamana graph..." << endl;
        auto* sh_atom  = reinterpret_cast<std::atomic<int32_t>*>(spatial_helper);
        auto* deg_atom = reinterpret_cast<std::atomic<int32_t>*>(helper_degrees);
        const int OV_LIM = 8;
        int* ov_buf = new int[n * OV_LIM];
        uint8_t* ov_cnt = new uint8_t[n]();
        PaddedLock* locks = new PaddedLock[LOCK_MASK + 1];
        for (int i = 0; i <= LOCK_MASK; i++) omp_init_lock(&locks[i].lock);

        vector<int> order(n); iota(order.begin(), order.end(), 0);
        mt19937 rng(1337); shuffle(order.begin(), order.end(), rng);
        mt19937 irng(12345); uniform_int_distribution<int> rn(0, (int)n - 1);
        for (size_t i = 0; i < n; i++) {
            for (int k = 0; k < SPATIAL_R; k++) { int r = rn(irng); while (r == (int)i) r = rn(irng); sh_atom[i * SPATIAL_R + k].store(r, memory_order_relaxed); }
            deg_atom[i].store(SPATIAL_R, memory_order_relaxed);
        }
        auto write_edges = [&](int node, const vector<int>& edges) {
            for (size_t k = 0; k < edges.size(); k++) sh_atom[(size_t)node * SPATIAL_R + k].store(edges[k], memory_order_relaxed);
            for (size_t k = edges.size(); k < (size_t)SPATIAL_R; k++) sh_atom[(size_t)node * SPATIAL_R + k].store(-1, memory_order_relaxed);
            deg_atom[node].store((int)edges.size(), memory_order_release);
        };

        for (float curr_alpha : {1.0f, cfg.alpha_build}) {
            int OD = (curr_alpha == 1.0f) ? 80 : 100;
            #pragma omp parallel
            {
                VisitedBitset vis(n);
                FlatSearchPool sp_pool;
                vector<int> all_vis; all_vis.reserve(512);
                int batch_ids[SPATIAL_R];
                alignas(32) int8_t q_s8[PADDED_DIMS];

                #pragma omp for schedule(dynamic, 128)
                for (size_t iter = 0; iter < n; iter++) {
                    int i = order[iter];
                    vis.clear_sparse(all_vis); all_vis.clear();
                    sp_pool.init(OD);
                    float qn = sq8_vecs[i].x_sq_norm, qi = 0, qc = 0; unpack_node_sq8(i, q_s8, qc, qi);

                    int sn = header->global_medoid_id;
                    vis.test_and_set(sn); all_vis.push_back(sn);
                    float sd = std::max(0.0f, sq8_vecs[sn].x_sq_norm + qn - 2.0f * sq8_dot_avx2(sq8_vecs[sn].sq8_vec, q_s8, qc) * sq8_vecs[sn].inv_sq8_scale * qi);
                    sp_pool.insert_valid(sn, sd);

                    while (true) {
                        int p_idx = sp_pool.next_unexpanded_idx();
                        if (p_idx < 0) break;
                        sp_pool.data[p_idx].mark_expanded();
                        int cid = sp_pool.data[p_idx].id();

                        int deg = deg_atom[cid].load(memory_order_acquire);
                        const auto* sh_row = &sh_atom[(size_t)cid * SPATIAL_R];
                        int nb_cnt = 0;
                        for (int k = 0; k < deg; k++) {
                            int nb = sh_row[k].load(memory_order_relaxed);
                            if (nb < 0 || (size_t)nb >= n || vis.test_and_set(nb)) continue;
                            all_vis.push_back(nb);
                            batch_ids[nb_cnt++] = nb;
                        }

                        int j = 0;
                        for (; j + 3 < nb_cnt; j += 4) {
                            if (j + 7 < nb_cnt) {
                                __builtin_prefetch(&sq8_vecs[batch_ids[j + 4]], 0, 2);
                                __builtin_prefetch(&sq8_vecs[batch_ids[j + 5]], 0, 2);
                                __builtin_prefetch(&sq8_vecs[batch_ids[j + 6]], 0, 2);
                                __builtin_prefetch(&sq8_vecs[batch_ids[j + 7]], 0, 2);
                            }
                            int b0 = batch_ids[j], b1 = batch_ids[j+1], b2 = batch_ids[j+2], b3 = batch_ids[j+3];
                            const SQ8VecType &v0 = sq8_vecs[b0], &v1 = sq8_vecs[b1], &v2 = sq8_vecs[b2], &v3 = sq8_vecs[b3];
                            float dots[4];
                            sq8_dot_4x_avx2(v0.sq8_vec, v1.sq8_vec, v2.sq8_vec, v3.sq8_vec, q_s8, qc, dots);
                            sp_pool.insert_valid(b0, std::max(0.0f, v0.x_sq_norm + qn - 2.0f * dots[0] * v0.inv_sq8_scale * qi));
                            sp_pool.insert_valid(b1, std::max(0.0f, v1.x_sq_norm + qn - 2.0f * dots[1] * v1.inv_sq8_scale * qi));
                            sp_pool.insert_valid(b2, std::max(0.0f, v2.x_sq_norm + qn - 2.0f * dots[2] * v2.inv_sq8_scale * qi));
                            sp_pool.insert_valid(b3, std::max(0.0f, v3.x_sq_norm + qn - 2.0f * dots[3] * v3.inv_sq8_scale * qi));
                        }
                        for (; j < nb_cnt; j++) {
                            int nb = batch_ids[j]; const SQ8VecType& sv = sq8_vecs[nb];
                            float nd = std::max(0.0f, sv.x_sq_norm + qn - 2.0f * sq8_dot_avx2(sv.sq8_vec, q_s8, qc) * sv.inv_sq8_scale * qi);
                            sp_pool.insert_valid(nb, nd);
                        }
                    }

                    omp_set_lock(&locks[i & LOCK_MASK].lock);
                    int md = deg_atom[i].load(memory_order_acquire);
                    for (int k = 0; k < md; k++) all_vis.push_back(sh_atom[(size_t)i * SPATIAL_R + k].load(memory_order_relaxed));
                    omp_unset_lock(&locks[i & LOCK_MASK].lock);
                    auto pf = spatial_robust_prune_sq8(i, all_vis, curr_alpha, SPATIAL_R);
                    omp_set_lock(&locks[i & LOCK_MASK].lock); write_edges(i, pf); omp_unset_lock(&locks[i & LOCK_MASK].lock);
                    for (int nb : pf) {
                        int li = nb & LOCK_MASK; omp_set_lock(&locks[li].lock);
                        bool ex = false; int deg = deg_atom[nb].load(memory_order_acquire);
                        for (int k = 0; k < deg; k++) if (sh_atom[(size_t)nb * SPATIAL_R + k].load(memory_order_relaxed) == i) { ex = true; break; }
                        if (!ex) for (int k = 0; k < ov_cnt[nb]; k++) if (ov_buf[(size_t)nb * OV_LIM + k] == i) { ex = true; break; }
                        if (!ex) {
                            if (deg < SPATIAL_R) { sh_atom[(size_t)nb * SPATIAL_R + deg].store(i, memory_order_relaxed); deg_atom[nb].store(deg + 1, memory_order_release); omp_unset_lock(&locks[li].lock); }
                            else {
                                ov_buf[(size_t)nb * OV_LIM + ov_cnt[nb]++] = i;
                                if (ov_cnt[nb] == OV_LIM) {
                                    vector<int> ac; ac.reserve(SPATIAL_R + OV_LIM);
                                    for (int k = 0; k < deg; k++) ac.push_back(sh_atom[(size_t)nb * SPATIAL_R + k].load(memory_order_relaxed));
                                    for (int k = 0; k < OV_LIM; k++) ac.push_back(ov_buf[(size_t)nb * OV_LIM + k]);
                                    ov_cnt[nb] = 0; omp_unset_lock(&locks[li].lock);
                                    auto pr = spatial_robust_prune_sq8(nb, ac, curr_alpha, SPATIAL_R);
                                    omp_set_lock(&locks[li].lock); write_edges(nb, pr); omp_unset_lock(&locks[li].lock);
                                } else omp_unset_lock(&locks[li].lock);
                            }
                        } else omp_unset_lock(&locks[li].lock);
                    }
                }
            }
            #pragma omp parallel for schedule(dynamic, 1024)
            for (size_t node = 0; node < n; node++) {
                int lim = ov_cnt[node]; if (lim == 0) continue;
                int li = node & LOCK_MASK; omp_set_lock(&locks[li].lock);
                int deg = deg_atom[node].load(memory_order_acquire);
                vector<int> ac; ac.reserve(SPATIAL_R + lim);
                for (int k = 0; k < deg; k++) ac.push_back(sh_atom[node * SPATIAL_R + k].load(memory_order_relaxed));
                for (int k = 0; k < lim; k++) ac.push_back(ov_buf[node * OV_LIM + k]);
                ov_cnt[node] = 0; omp_unset_lock(&locks[li].lock);
                auto pr = spatial_robust_prune_sq8((int)node, ac, curr_alpha, SPATIAL_R);
                omp_set_lock(&locks[li].lock); write_edges((int)node, pr); omp_unset_lock(&locks[li].lock);
            }
        }
        for (int i = 0; i <= LOCK_MASK; i++) omp_destroy_lock(&locks[i].lock);
        delete[] locks; delete[] ov_buf; delete[] ov_cnt;
    }

    void joint_robust_prune_3subgraphs_fast(int p, const vector<int>& existing_nb, const vector<int>& V, float alpha, PruneScratch& sc) {
        sc.cand_set.clear();
        sc.cand_set.insert(sc.cand_set.end(), V.begin(), V.end());
        sc.cand_set.insert(sc.cand_set.end(), existing_nb.begin(), existing_nb.end());
        sort(sc.cand_set.begin(), sc.cand_set.end());
        sc.cand_set.erase(unique(sc.cand_set.begin(), sc.cand_set.end()), sc.cand_set.end());

        int sp_edges[64], sp_deg = 0;
        for (int k = 0; k < SPATIAL_R; k++) { int se = spatial_helper[(size_t)p * SPATIAL_R + k]; if (se < 0) break; sp_edges[sp_deg++] = se; }
        auto in_sp_helper = [&](int id) -> bool { for (int k = 0; k < sp_deg; k++) if (sp_edges[k] == id) return true; return false; };

        alignas(32) int8_t p_s8[PADDED_DIMS], v_s8[PADDED_DIMS];
        float p_corr = 0, p_inv = 0; unpack_node_sq8(p, p_s8, p_corr, p_inv);
        float p_norm = sq8_vecs[p].x_sq_norm;

        sc.cmeta.clear();
        for (int v : sc.cand_set) {
            if (v < 0 || (size_t)v >= header->num_nodes || v == p || in_sp_helper(v)) continue;
            float rd = sq8_dot_avx2(sq8_vecs[v].sq8_vec, p_s8, p_corr);
            float dv = std::max(0.0f, p_norm + sq8_vecs[v].x_sq_norm - 2.0f * rd * p_inv * sq8_vecs[v].inv_sq8_scale);
            float dr = dist_A_rng_fast(p, v), dc = dist_A_cat_fast(p, v);
            sc.cmeta.push_back({v, dv, dr, dc, dc * header->inv_sigma_subset + dr * header->inv_sigma_price});
        }
        sc.V_prime.clear();
        if (sc.cmeta.empty()) return;

        auto in_V_prime = [&](int id) -> bool { for (int x : sc.V_prime) if (x == id) return true; return false; };

        alignas(32) uint8_t vt_u8[max_degree][PADDED_DIMS];
        float vt_norm[max_degree], vt_inv[max_degree], vt_pen[max_degree];

        auto prune_bucket = [&](int bucket_budget) {
            if (bucket_budget <= 0 || (int)sc.V_prime.size() >= max_degree) return;
            sort(sc.b_cands.begin(), sc.b_cands.end());
            int vt_cnt = 0, added_new = 0;

            for (const auto& c : sc.b_cands) {
                if (added_new >= bucket_budget || (int)sc.V_prime.size() >= max_degree) break;
                int vid = sc.cmeta[c.id].id;
                bool already = in_V_prime(vid);
                if (already && vt_cnt >= bucket_budget * 2) continue;

                bool keep = true;
                if (vt_cnt > 0) {
                    float vc = 0, vi = 0; unpack_node_sq8(vid, v_s8, vc, vi);
                    float v_norm = sq8_vecs[vid].x_sq_norm;
                    float thresh_d = c.v_dist;
                    int j = 0;
                    for (; j + 3 < vt_cnt; j += 4) {
                        float dots[4];
                        sq8_dot_4x_avx2(vt_u8[j], vt_u8[j+1], vt_u8[j+2], vt_u8[j+3], v_s8, vc, dots);
                        if (alpha * std::max(0.0f, vt_norm[j]   + v_norm - 2.0f * dots[0] * vi * vt_inv[j])   <= thresh_d ||
                            alpha * std::max(0.0f, vt_norm[j+1] + v_norm - 2.0f * dots[1] * vi * vt_inv[j+1]) <= thresh_d ||
                            alpha * std::max(0.0f, vt_norm[j+2] + v_norm - 2.0f * dots[2] * vi * vt_inv[j+2]) <= thresh_d ||
                            alpha * std::max(0.0f, vt_norm[j+3] + v_norm - 2.0f * dots[3] * vi * vt_inv[j+3]) <= thresh_d) {
                            keep = false; break;
                        }
                    }
                    for (; keep && j < vt_cnt; j++) {
                        if (vt_pen[j] <= c.penalty + 1e-4f) {
                            float rd = sq8_dot_avx2(vt_u8[j], v_s8, vc);
                            if (alpha * std::max(0.0f, vt_norm[j] + v_norm - 2.0f * rd * vi * vt_inv[j]) <= thresh_d) { keep = false; break; }
                        }
                    }
                }
                if (keep) {
                    if (vt_cnt < max_degree) {
                        memcpy(vt_u8[vt_cnt], sq8_vecs[vid].sq8_vec, PADDED_DIMS);
                        vt_norm[vt_cnt] = sq8_vecs[vid].x_sq_norm;
                        vt_inv[vt_cnt]  = sq8_vecs[vid].inv_sq8_scale;
                        vt_pen[vt_cnt]  = c.penalty;
                        vt_cnt++;
                    }
                    if (!already) { sc.V_prime.push_back(vid); added_new++; }
                }
            }
        };

        const NodeThresholds& nt = node_thresh[p];
        int nc = (int)sc.cmeta.size();
        sc.b_cands.resize(nc);

        if (!cfg.use_three_thresholds) {
            int j0 = cfg.b_jnt / 2, j1 = cfg.b_jnt - j0;
            int c0 = cfg.b_cat / 2, c1 = cfg.b_cat - c0;
            int r0 = cfg.b_rng / 2, r1 = cfg.b_rng - r0;
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { sc.cmeta[i].d_jnt, sc.cmeta[i].v_dist, i }; prune_bucket(j0);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_jnt - nt.t_jnt_1), sc.cmeta[i].v_dist, i }; prune_bucket(j1);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { sc.cmeta[i].d_cat * header->inv_sigma_subset, sc.cmeta[i].v_dist, i }; prune_bucket(c0);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_cat - nt.t_cat_1) * header->inv_sigma_subset, sc.cmeta[i].v_dist, i }; prune_bucket(c1);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { sc.cmeta[i].d_rng * header->inv_sigma_price, sc.cmeta[i].v_dist, i }; prune_bucket(r0);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_rng - nt.t_rng_1) * header->inv_sigma_price, sc.cmeta[i].v_dist, i }; prune_bucket(r1);
        } else {
            int j0 = cfg.b_jnt / 3, j1 = cfg.b_jnt / 3, j10 = cfg.b_jnt - j0 - j1;
            int c0 = cfg.b_cat / 3, c1 = cfg.b_cat / 3, c10 = cfg.b_cat - c0 - c1;
            int r0 = cfg.b_rng / 3, r1 = cfg.b_rng / 3, r10 = cfg.b_rng - r0 - r1;
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { sc.cmeta[i].d_jnt, sc.cmeta[i].v_dist, i }; prune_bucket(j0);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_jnt - nt.t_jnt_1), sc.cmeta[i].v_dist, i }; prune_bucket(j1);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_jnt - nt.t_jnt_10), sc.cmeta[i].v_dist, i }; prune_bucket(j10);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { sc.cmeta[i].d_cat * header->inv_sigma_subset, sc.cmeta[i].v_dist, i }; prune_bucket(c0);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_cat - nt.t_cat_1) * header->inv_sigma_subset, sc.cmeta[i].v_dist, i }; prune_bucket(c1);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_cat - nt.t_cat_10) * header->inv_sigma_subset, sc.cmeta[i].v_dist, i }; prune_bucket(c10);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { sc.cmeta[i].d_rng * header->inv_sigma_price, sc.cmeta[i].v_dist, i }; prune_bucket(r0);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_rng - nt.t_rng_1) * header->inv_sigma_price, sc.cmeta[i].v_dist, i }; prune_bucket(r1);
            for (int i = 0; i < nc; i++) sc.b_cands[i] = { std::max(0.0f, sc.cmeta[i].d_rng - nt.t_rng_10) * header->inv_sigma_price, sc.cmeta[i].v_dist, i }; prune_bucket(r10);
        }
    }

   void greedy_search_build_queues(int start_node, int insert_id, int L_q, BuildWorkspace& ws) {
        int num_q = cfg.use_three_thresholds ? 9 : 6;
        ws.reset(L_q, num_q);
        alignas(32) int8_t q_sq8[PADDED_DIMS];
        float q_norm = sq8_vecs[insert_id].x_sq_norm, q_inv = 0, q_corr = 0;
        unpack_node_sq8(insert_id, q_sq8, q_corr, q_inv);
        const NodeThresholds& nt = node_thresh[insert_id];

        int b_ids[160];
        float b_pens[160][9];

        auto process_batch = [&](int cnt) {
            int j = 0;
            for (; j + 3 < cnt; j += 4) {
                if (j + 7 < cnt) {
                    __builtin_prefetch(&sq8_vecs[b_ids[j+4]], 0, 2); __builtin_prefetch(&sq8_vecs[b_ids[j+5]], 0, 2);
                    __builtin_prefetch(&sq8_vecs[b_ids[j+6]], 0, 2); __builtin_prefetch(&sq8_vecs[b_ids[j+7]], 0, 2);
                }
                int id0 = b_ids[j], id1 = b_ids[j+1], id2 = b_ids[j+2], id3 = b_ids[j+3];
                const SQ8VecType &v0 = sq8_vecs[id0], &v1 = sq8_vecs[id1], &v2 = sq8_vecs[id2], &v3 = sq8_vecs[id3];
                float dots[4]; sq8_dot_4x_avx2(v0.sq8_vec, v1.sq8_vec, v2.sq8_vec, v3.sq8_vec, q_sq8, q_corr, dots);
                float dv[4] = {
                    std::max(0.0f, v0.x_sq_norm + q_norm - 2.0f * dots[0] * v0.inv_sq8_scale * q_inv),
                    std::max(0.0f, v1.x_sq_norm + q_norm - 2.0f * dots[1] * v1.inv_sq8_scale * q_inv),
                    std::max(0.0f, v2.x_sq_norm + q_norm - 2.0f * dots[2] * v2.inv_sq8_scale * q_inv),
                    std::max(0.0f, v3.x_sq_norm + q_norm - 2.0f * dots[3] * v3.inv_sq8_scale * q_inv)
                };
                for (int r = 0; r < 4; r++) for (int q = 0; q < num_q; q++) ws.pools[q].insert_lex(b_ids[j+r], b_pens[j+r][q], dv[r]);
            }
            for (; j < cnt; j++) {
                int nb = b_ids[j]; const SQ8VecType& sv = sq8_vecs[nb];
                float dv = std::max(0.0f, sv.x_sq_norm + q_norm - 2.0f * sq8_dot_avx2(sv.sq8_vec, q_sq8, q_corr) * sv.inv_sq8_scale * q_inv);
                for (int q = 0; q < num_q; q++) ws.pools[q].insert_lex(nb, b_pens[j][q], dv);
            }
        };

        auto filter_cand = [&](int nb, int& cnt) {
            if (nb < 0 || (size_t)nb >= header->num_nodes || ws.vis.test_and_set(nb)) return;
            ws.all_visited.push_back(nb);
            float dr = dist_A_rng_fast(insert_id, nb), dc = dist_A_cat_fast(insert_id, nb);
            float dj = dc * header->inv_sigma_subset + dr * header->inv_sigma_price;
            float p[9] = {
                dr * header->inv_sigma_price, std::max(0.0f, dr - nt.t_rng_1) * header->inv_sigma_price,
                dc * header->inv_sigma_subset, std::max(0.0f, dc - nt.t_cat_1) * header->inv_sigma_subset,
                dj, std::max(0.0f, dj - nt.t_jnt_1),
                std::max(0.0f, dr - nt.t_rng_10) * header->inv_sigma_price,
                std::max(0.0f, dc - nt.t_cat_10) * header->inv_sigma_subset,
                std::max(0.0f, dj - nt.t_jnt_10)
            };
            bool any_win = false;
            for (int q = 0; q < num_q; q++) if (ws.pools[q].can_win_pool(p[q], 0.0f)) { any_win = true; break; }
            if (!any_win) return;
            b_ids[cnt] = nb; memcpy(b_pens[cnt], p, num_q * sizeof(float)); cnt++;
        };

        // ---- INITIAL SEEDING (1 Medoid + 1 Spatial + 1 Range VP + All Category VPs) ----
        int ic = 0;
        filter_cand(start_node, ic);

        int sp0 = spatial_helper[(size_t)insert_id * SPATIAL_R];
        if (sp0 >= 0) filter_cand(sp0, ic);

        int rb = price_bucket[insert_id];
        const auto& rvps = range_bucket_vantage_points[rb];
        if (!rvps.empty()) filter_cand(rvps[insert_id % rvps.size()], ic);

        for (int s = 0; s < n_CATS; s++) {
            int my_cat = use_packed_u8_meta ? (int)fast_meta[insert_id].cats[s]
                                            : (int)fast_cats16[(size_t)insert_id * PADDED_CATS + s];
            if (my_cat >= 0 && my_cat < max_cat_cardinality) {
                const auto& cvps = dynamic_vantage_points[s][my_cat];
                if (!cvps.empty()) filter_cand(cvps[insert_id % cvps.size()], ic);
            }
        }
        if (ic > 0) process_batch(ic);

        // ---- MAIN 6 (2 THRESHOLDS) / 9 (3 THRESHOLDS)-QUEUE BUILD SEARCH LOOP      ----
        while (true) {
            bool active = false; int curr_nodes[9] = {-1,-1,-1,-1,-1,-1,-1,-1,-1};
            for (int q = 0; q < num_q; q++) {
                int pi = ws.pools[q].next_unexpanded_idx();
                if (pi >= 0) { ws.pools[q].data[pi].mark_expanded(); curr_nodes[q] = ws.pools[q].data[pi].id(); active = true; }
            }
            if (!active) break;

            for (int q = 0; q < num_q; q++) {
                int cid = curr_nodes[q]; if (cid == -1) continue;
                bool dup_cid = false;
                for (int prev = 0; prev < q; prev++) if (curr_nodes[prev] == cid) { dup_cid = true; break; }
                if (dup_cid) continue;

                int b_cnt = 0;
                int deg = nodes[cid].num_neighbours; const int32_t* jnb = nodes[cid].neighbours;
                for (int i = 0; i < deg; i++) {
                    if (i + 4 < deg && jnb[i + 4] >= 0) { ws.vis.prefetch(jnb[i + 4]); __builtin_prefetch(&fast_meta[jnb[i + 4]], 0, 1); }
                    if (jnb[i] >= 0) filter_cand(jnb[i], b_cnt);
                }
                const int32_t* sh = &spatial_helper[(size_t)cid * SPATIAL_R];
                int hlim = std::min(32, helper_degrees[cid]);
                for (int k = 0; k < hlim; k++) {
                    if (sh[k] < 0) break;
                    if (k + 4 < hlim && sh[k + 4] >= 0) { ws.vis.prefetch(sh[k + 4]); __builtin_prefetch(&fast_meta[sh[k + 4]], 0, 1); }
                    filter_cand(sh[k], b_cnt);
                }
                if (b_cnt > 0) process_batch(b_cnt);
            }
        }
    }

    void build_3subgraph_jag_index(float alpha) {
        size_t n = header->num_nodes;
        const int OV_LIM = 48; 
        int* ov_buf = new int[n * OV_LIM]; uint8_t* ov_cnt = new uint8_t[n]();
        PaddedLock* locks = new PaddedLock[LOCK_MASK + 1];
        for (int i = 0; i <= LOCK_MASK; i++) omp_init_lock(&locks[i].lock);
        vector<int> order(n); iota(order.begin(), order.end(), 0);
        mt19937 rng(42); shuffle(order.begin(), order.end(), rng);

        for (float curr_alpha : {alpha}) {
            auto tp = chrono::steady_clock::now();
            int L_q = 36;
            #pragma omp parallel
            {
                BuildWorkspace ws(n);
                PruneScratch sc;
                vector<int> out_copy; out_copy.reserve(max_degree);

                #pragma omp for schedule(dynamic, 128)
                for (size_t iter = 0; iter < n; iter++) {
                    int i = order[iter];
                    if (iter % 250000 == 0 && iter > 0) {
                        double el = chrono::duration<double>(chrono::steady_clock::now() - tp).count();
                        cout << "  [JAG Pass " << fixed << setprecision(1) << curr_alpha << "] "
                             << iter << " / " << n << " (" << setprecision(0) << (iter / el) << " nodes/s)" << endl;
                    }
                    greedy_search_build_queues(header->global_medoid_id, i, L_q, ws);

                    omp_set_lock(&locks[i & LOCK_MASK].lock);
                    sc.cur_nb.assign(nodes[i].neighbours, nodes[i].neighbours + nodes[i].num_neighbours);
                    omp_unset_lock(&locks[i & LOCK_MASK].lock);

                    joint_robust_prune_3subgraphs_fast(i, sc.cur_nb, ws.all_visited, curr_alpha, sc);
                    out_copy = sc.V_prime;

                    omp_set_lock(&locks[i & LOCK_MASK].lock);
                    nodes[i].num_neighbours = (int)out_copy.size();
                    for (int k = 0; k < (int)out_copy.size(); k++) nodes[i].neighbours[k] = out_copy[k];
                    for (int k = (int)out_copy.size(); k < max_degree; k++) nodes[i].neighbours[k] = -1;
                    omp_unset_lock(&locks[i & LOCK_MASK].lock);

                    for (int nb : out_copy) {
                        if (nb < 0) continue;
                        int li = nb & LOCK_MASK; omp_set_lock(&locks[li].lock);
                        bool ex = false; int deg = nodes[nb].num_neighbours;
                        for (int k = 0; k < deg; k++) if (nodes[nb].neighbours[k] == i) { ex = true; break; }
                        if (!ex) for (int k = 0; k < ov_cnt[nb]; k++) if (ov_buf[(size_t)nb * OV_LIM + k] == i) { ex = true; break; }
                        if (!ex) {
                            if (deg < max_degree) {
                                nodes[nb].neighbours[nodes[nb].num_neighbours++] = i;
                                omp_unset_lock(&locks[li].lock);
                            } else {
                                ov_buf[(size_t)nb * OV_LIM + ov_cnt[nb]++] = i;
                                if (ov_cnt[nb] == OV_LIM) {
                                    sc.ac_buf.assign(&ov_buf[(size_t)nb * OV_LIM], &ov_buf[(size_t)nb * OV_LIM] + OV_LIM);
                                    sc.cur_nb.assign(nodes[nb].neighbours, nodes[nb].neighbours + nodes[nb].num_neighbours);
                                    ov_cnt[nb] = 0;
                                    omp_unset_lock(&locks[li].lock);
                                    joint_robust_prune_3subgraphs_fast(nb, sc.cur_nb, sc.ac_buf, curr_alpha, sc);
                                    omp_set_lock(&locks[li].lock);
                                    nodes[nb].num_neighbours = (int)sc.V_prime.size();
                                    for (int k = 0; k < (int)sc.V_prime.size(); k++) nodes[nb].neighbours[k] = sc.V_prime[k];
                                    for (int k = (int)sc.V_prime.size(); k < max_degree; k++) nodes[nb].neighbours[k] = -1;
                                    omp_unset_lock(&locks[li].lock);
                                } else omp_unset_lock(&locks[li].lock);
                            }
                        } else omp_unset_lock(&locks[li].lock);
                    }
                }
            }
            #pragma omp parallel
            {
                PruneScratch sc;
                #pragma omp for schedule(dynamic, 1024)
                for (size_t node = 0; node < n; node++) {
                    int lim = ov_cnt[node]; if (lim == 0) continue;
                    int li = node & LOCK_MASK; omp_set_lock(&locks[li].lock);
                    sc.ac_buf.assign(&ov_buf[node * OV_LIM], &ov_buf[node * OV_LIM] + lim);
                    sc.cur_nb.assign(nodes[node].neighbours, nodes[node].neighbours + nodes[node].num_neighbours);
                    ov_cnt[node] = 0;
                    omp_unset_lock(&locks[li].lock);
                    joint_robust_prune_3subgraphs_fast((int)node, sc.cur_nb, sc.ac_buf, curr_alpha, sc);
                    omp_set_lock(&locks[li].lock);
                    nodes[node].num_neighbours = (int)sc.V_prime.size();
                    for (int k = 0; k < (int)sc.V_prime.size(); k++) nodes[node].neighbours[k] = sc.V_prime[k];
                    for (int k = (int)sc.V_prime.size(); k < max_degree; k++) nodes[node].neighbours[k] = -1;
                    omp_unset_lock(&locks[li].lock);
                }
            }
            cout << "  -> Pass " << fixed << setprecision(1) << curr_alpha << " done in "
                 << chrono::duration<double>(chrono::steady_clock::now() - tp).count() << "s!" << endl;
        }
        for (int i = 0; i <= LOCK_MASK; i++) omp_destroy_lock(&locks[i].lock);
        delete[] locks; delete[] ov_buf; delete[] ov_cnt;
    }

    void build_inverted_index_and_vantage_points() {
        size_t n = header->num_nodes;
        int detected_max = 0;
        for (size_t i = 0; i < n; i++) for (int c = 0; c < n_CATS; c++) if (nodes[i].categories[c] > detected_max) detected_max = nodes[i].categories[c];
        max_cat_cardinality = std::max(64, detected_max + 1);
        use_packed_u8_meta = (max_cat_cardinality <= 255 && n_CATS <= 12);
        if (!use_packed_u8_meta) fast_cats16 = new int16_t[n * PADDED_CATS];

        sorted_prices.clear(); sorted_prices.reserve(n);
        inverted_lists.assign(n_CATS, vector<vector<pair<float, int>>>(max_cat_cardinality));
        category_doc_counts.assign(n_CATS, vector<int32_t>(max_cat_cardinality, 0));

        for (size_t i = 0; i < n; i++) {
            float p = nodes[i].price; fast_meta[i].price = p;
            for (int c = 0; c < n_CATS; c++) {
                int cat = nodes[i].categories[c];
                if (use_packed_u8_meta) fast_meta[i].cats[c] = (uint8_t)cat;
                else fast_cats16[i * PADDED_CATS + c] = (int16_t)cat;
                if (cat >= 0 && cat < max_cat_cardinality) { inverted_lists[c][cat].push_back({p, (int)i}); category_doc_counts[c][cat]++; }
            }
            sorted_prices.push_back({p, (int)i});
        }
        sort(sorted_prices.begin(), sorted_prices.end());
        price_bucket.resize(n);
        for (size_t pos = 0; pos < n; pos++) {
            price_bucket[sorted_prices[pos].second] = (uint8_t)std::min((size_t)63, (pos * 64) / n);
        }
        for (int s = 0; s < n_CATS; s++) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < max_cat_cardinality; i++) if (!inverted_lists[s][i].empty()) sort(inverted_lists[s][i].begin(), inverted_lists[s][i].end());
        }

        auto run_fps_sq8 = [&](const vector<int>& pool, int target_vps) -> vector<int> {
            if (pool.empty()) return {};
            vector<int> sub;
            if (pool.size() > 2048) {
                size_t step = pool.size() / 2048;
                for (size_t idx = 0; idx < pool.size() && sub.size() < 2048; idx += step) sub.push_back(pool[idx]);
            } else sub = pool;
            vector<int> out = {sub[0]}; vector<float> mind(sub.size(), 1e30f);
            alignas(32) int8_t lv_s8[PADDED_DIMS];
            while ((int)out.size() < target_vps && out.size() < sub.size()) {
                int lv = out.back(); float lc = 0, li = 0; unpack_node_sq8(lv, lv_s8, lc, li);
                float ln = sq8_vecs[lv].x_sq_norm; int bn = sub[0]; float mmd = -1.0f;
                for (size_t i = 0; i < sub.size(); i++) {
                    int c = sub[i];
                    float d = ln + sq8_vecs[c].x_sq_norm - 2.0f * sq8_dot_avx2(sq8_vecs[c].sq8_vec, lv_s8, lc) * li * sq8_vecs[c].inv_sq8_scale;
                    if (d < mind[i]) mind[i] = d;
                    if (mind[i] > mmd) { mmd = mind[i]; bn = c; }
                }
                out.push_back(bn);
            }
            return out;
        };

        range_bucket_vantage_points.assign(64, {});
        size_t bsize = (n + 63) / 64;
        #pragma omp parallel for schedule(dynamic, 1)
        for (int b = 0; b < 64; b++) {
            size_t s = (size_t)b * bsize, e = std::min(n, s + bsize);
            if (s >= e) continue;
            vector<int> bp; bp.reserve(e - s);
            for (size_t i = s; i < e; i++) bp.push_back(sorted_prices[i].second);
            range_bucket_vantage_points[b] = run_fps_sq8(bp, 32);
        }
        dynamic_vantage_points.assign(n_CATS, vector<vector<int>>(max_cat_cardinality));
        for (int c = 0; c < n_CATS; c++) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int cat = 0; cat < max_cat_cardinality; cat++) {
                if (inverted_lists[c][cat].empty()) continue;
                vector<int> pool; pool.reserve(inverted_lists[c][cat].size());
                for (const auto& pr : inverted_lists[c][cat]) pool.push_back(pr.second);
                dynamic_vantage_points[c][cat] = run_fps_sq8(pool, std::max(16, std::min(256, (int)(pool.size() / 150))));
            }
        }
    }

    pair<vector<NitroCandidate>, size_t> greedy_search_query(
        const float* __restrict__ q_vec, const int32_t* __restrict__ q_cats,
        const float* __restrict__ q_rng, int L, VisitedBitset& vis, FlatSearchPool& pool)
    {
        vis.clear();
        pool.init(L);
        size_t dist_comps = 0, n = header->num_nodes;

        int active_slot = -1, active_cat = -1, num_active_cats = 0, min_cat_count = (int)n;
        for (int c = 0; c < n_CATS; c++) {
            int tc = q_cats[c]; if (tc < 0) continue;
            num_active_cats++;
            if (tc < max_cat_cardinality && category_doc_counts[c][tc] < min_cat_count) {
                min_cat_count = category_doc_counts[c][tc]; active_slot = c; active_cat = tc;
            }
        }
        bool has_cat = (num_active_cats > 0), multi_cat = (num_active_cats > 1), has_rng = (q_rng[0] != -1.0f);
        bool is_pure_spatial = (!has_cat && !has_rng);
        float rng_min = q_rng[0], rng_max = q_rng[1];

        int exact_valid_docs = (int)n;
        auto cat_lo = inverted_lists[0][0].cend(), cat_hi = inverted_lists[0][0].cend();
        auto rng_lo = sorted_prices.cend(), rng_hi = sorted_prices.cend();
        if (has_cat && active_slot != -1) {
            const auto& plist = inverted_lists[active_slot][active_cat];
            if (has_rng) {
                cat_lo = std::lower_bound(plist.cbegin(), plist.cend(), rng_min, [](const pair<float,int>& a, float v){ return a.first < v; });
                cat_hi = std::upper_bound(plist.cbegin(), plist.cend(), rng_max, [](float v, const pair<float,int>& a){ return v < a.first; });
            } else { cat_lo = plist.cbegin(); cat_hi = plist.cend(); }
            exact_valid_docs = std::distance(cat_lo, cat_hi);
        } else if (has_rng) {
            rng_lo = std::lower_bound(sorted_prices.cbegin(), sorted_prices.cend(), rng_min, [](const pair<float,int>& a, float v){ return a.first < v; });
            rng_hi = std::upper_bound(sorted_prices.cbegin(), sorted_prices.cend(), rng_max, [](float v, const pair<float,int>& a){ return v < a.first; });
            exact_valid_docs = std::distance(rng_lo, rng_hi);
        }

        alignas(32) int8_t q_sq8[PADDED_DIMS];
        float q_sq_norm = 0, q_inv_scale = 0, q_corr = 0;
        quantize_vec_sq8(q_vec, q_sq8, q_sq_norm, q_inv_scale, q_corr);
        const float q_sqrt_norm = sqrtf(std::max(0.0f, q_sq_norm));
        const float sqrt_D      = sqrtf((float)n_DIMS);

        // Route A: Fast INT7 Slice Scan using SoA 'sq8_vecs' + 4x Unrolled AVX2 (BRUTE FORCE)
        if (!is_pure_spatial && cfg.scan_threshold > 0 && exact_valid_docs <= cfg.scan_threshold) {
            int rerank_pool = std::min(exact_valid_docs, std::max(L, 64));
            pool.init(rerank_pool);
            auto scan_range = [&](auto lo, auto hi) {
                for (auto it = lo; it != hi; ++it) {
                    int doc_id = it->second;
                    if (multi_cat && !passes_valid_fast(doc_id, true, active_slot, active_cat, true, q_cats, false, 0, 0)) continue;
                    dist_comps++;
                    const SQ8VecType& sv = sq8_vecs[doc_id];
                    float dv = std::max(0.0f, sv.x_sq_norm + q_sq_norm - 2.0f * sq8_dot_avx2(sv.sq8_vec, q_sq8, q_corr) * sv.inv_sq8_scale * q_inv_scale);
                    pool.insert_valid(doc_id, dv);
                }
            };
            if (has_cat && active_slot != -1) scan_range(cat_lo, cat_hi);
            else if (has_rng) scan_range(rng_lo, rng_hi);

            vector<NitroCandidate> res; res.reserve(pool.size);
            for (int i = 0; i < pool.size; i++) {
                int id = pool.data[i].id();
                float ex_d = std::max(0.0f, sq8_vecs[id].x_sq_norm + q_sq_norm - 2.0f * exact_dot(&exact_fp32_vectors[(size_t)id * n_DIMS], q_vec));
                res.push_back({0.0f, ex_d, id});
            }
            sort(res.begin(), res.end());
            if ((int)res.size() > L) res.resize(L);
            return {res, dist_comps};
        }

        // Route B: Graph Traversal (No Brute FOrce)
        bool valid_found = false;

        auto push_seed = [&](int sid) {
            if (sid < 0 || (size_t)sid >= n || vis.test_and_set(sid)) return;
            float pen = is_pure_spatial ? 0.0f : dist_F_fast(sid, has_cat, active_slot, active_cat, multi_cat, q_cats, has_rng, rng_min, rng_max);
            if (pen == 0.0f) {
                if (!valid_found) { valid_found = true; pool.clear(); }
                dist_comps++;
                const SQ8VecType& sv = sq8_vecs[sid];
                float dv = std::max(0.0f, sv.x_sq_norm + q_sq_norm - 2.0f * sq8_dot_avx2(sv.sq8_vec, q_sq8, q_corr) * sv.inv_sq8_scale * q_inv_scale);
                pool.insert_valid(sid, dv);
            } else if (!valid_found) {
                pool.insert_penalty(sid, pen);
            }
        };

        if (is_pure_spatial) {
            push_seed(header->global_medoid_id);
        } else {
            vector<int> vp_pool; vp_pool.reserve(256);
            if (has_cat && active_slot != -1) {
                for (int vp : dynamic_vantage_points[active_slot][active_cat]) {
                    if (passes_valid_fast(vp, true, active_slot, active_cat, multi_cat, q_cats, has_rng, rng_min, rng_max)) vp_pool.push_back(vp);
                }
            } else if (has_rng) {
                int s_idx = std::distance(sorted_prices.cbegin(), rng_lo), e_idx = std::distance(sorted_prices.cbegin(), rng_hi);
                size_t bsize = (n + 63) / 64;
                int b0 = std::max(0, (int)(s_idx / bsize)), b1 = std::min(63, (int)(e_idx / bsize));
                int stride = std::max(1, (b1 - b0 + 1) / 8);
                for (int b = b0; b <= b1; b += stride) {
                    for (int vp : range_bucket_vantage_points[b]) if (fast_meta[vp].price >= rng_min && fast_meta[vp].price <= rng_max) vp_pool.push_back(vp);
                }
            }
            vector<pair<float, int>> vs; vs.reserve(vp_pool.size());
            for (int vp : vp_pool) {
                dist_comps++;
                const SQ8VecType& sv = sq8_vecs[vp];
                float dv = std::max(0.0f, sv.x_sq_norm + q_sq_norm - 2.0f * sq8_dot_avx2(sv.sq8_vec, q_sq8, q_corr) * sv.inv_sq8_scale * q_inv_scale);
                vs.push_back({dv, vp});
            }
            sort(vs.begin(), vs.end());
            int num_starts = std::min(16, std::max(8, L / 8)), pushed = 0;
            for (const auto& pr : vs) {
                push_seed(pr.second);
                if (++pushed >= num_starts) break;
            }
            if (pool.size == 0) push_seed(header->global_medoid_id);
        }

        int valid_cands[160];

        while (true) {
            int p_idx = pool.next_unexpanded_idx();
            if (p_idx < 0) break;
            pool.data[p_idx].mark_expanded();
            int cid = pool.data[p_idx].id();
            int n_valid = 0;

            auto inspect_edge = [&](int nb) {
                if (vis.test_and_set(nb)) return;
                if (is_pure_spatial) {
                    valid_cands[n_valid++] = nb;
                    return;
                }
                if (valid_found) {
                    if (passes_valid_fast(nb, has_cat, active_slot, active_cat, multi_cat, q_cats, has_rng, rng_min, rng_max)) {
                        valid_cands[n_valid++] = nb;
                    }
                } else {
                    float pen = dist_F_fast(nb, has_cat, active_slot, active_cat, multi_cat, q_cats, has_rng, rng_min, rng_max);
                    if (pen == 0.0f) {
                        valid_found = true; pool.clear();
                        valid_cands[n_valid++] = nb;
                    } else {
                        pool.insert_penalty(nb, pen);
                    }
                }
            };

            // Stage 1: Scan ALL 64 Spatial Helper edges + ALL 92 JAG edges 
            const int32_t* sh = &spatial_helper[(size_t)cid * SPATIAL_R];
            for (int k = 0; k < SPATIAL_R; k++) {
                int nb = sh[k]; if (nb < 0) break;
                if (k + 4 < SPATIAL_R && sh[k + 4] >= 0) {
                    int fn = sh[k + 4];
                    vis.prefetch(fn);
                    if (!is_pure_spatial) __builtin_prefetch(&fast_meta[fn], 0, 1);
                }
                inspect_edge(nb);
            }

            if (!is_pure_spatial) {
                int deg = nodes[cid].num_neighbours;
                const int32_t* jnb = nodes[cid].neighbours;
                for (int k = 0; k < deg; k++) {
                    int nb = jnb[k]; if (nb < 0) continue;
                    if (k + 4 < deg && jnb[k + 4] >= 0) {
                        int fn = jnb[k + 4];
                        vis.prefetch(fn);
                        __builtin_prefetch(&fast_meta[fn], 0, 1);
                    }
                    inspect_edge(nb);
                }
            }

            // Stage 2: 4-Way Unrolled AVX2 Batch Dot Product on 128B Huge-Page 'sq8_vecs'
            int j = 0;
            for (; j + 3 < n_valid; j += 4) {
                if (j + 7 < n_valid) {
                    __builtin_prefetch(&sq8_vecs[valid_cands[j + 4]], 0, 2);
                    __builtin_prefetch(&sq8_vecs[valid_cands[j + 5]], 0, 2);
                    __builtin_prefetch(&sq8_vecs[valid_cands[j + 6]], 0, 2);
                    __builtin_prefetch(&sq8_vecs[valid_cands[j + 7]], 0, 2);
                }
                int id0 = valid_cands[j], id1 = valid_cands[j + 1], id2 = valid_cands[j + 2], id3 = valid_cands[j + 3];
                const SQ8VecType &v0 = sq8_vecs[id0], &v1 = sq8_vecs[id1], &v2 = sq8_vecs[id2], &v3 = sq8_vecs[id3];
                float dots[4];
                sq8_dot_4x_avx2(v0.sq8_vec, v1.sq8_vec, v2.sq8_vec, v3.sq8_vec, q_sq8, q_corr, dots);
                dist_comps += 4;

                float d0 = std::max(0.0f, v0.x_sq_norm + q_sq_norm - 2.0f * dots[0] * v0.inv_sq8_scale * q_inv_scale);
                float d1 = std::max(0.0f, v1.x_sq_norm + q_sq_norm - 2.0f * dots[1] * v1.inv_sq8_scale * q_inv_scale);
                float d2 = std::max(0.0f, v2.x_sq_norm + q_sq_norm - 2.0f * dots[2] * v2.inv_sq8_scale * q_inv_scale);
                float d3 = std::max(0.0f, v3.x_sq_norm + q_sq_norm - 2.0f * dots[3] * v3.inv_sq8_scale * q_inv_scale);

                pool.insert_valid(id0, d0);
                pool.insert_valid(id1, d1);
                pool.insert_valid(id2, d2);
                pool.insert_valid(id3, d3);
            }
            for (; j < n_valid; j++) {
                int nb = valid_cands[j];
                const SQ8VecType& sv = sq8_vecs[nb];
                dist_comps++;
                float rd = sq8_dot_avx2(sv.sq8_vec, q_sq8, q_corr);
                float dv = std::max(0.0f, sv.x_sq_norm + q_sq_norm - 2.0f * rd * sv.inv_sq8_scale * q_inv_scale);
                pool.insert_valid(nb, dv);
            }
        }

        // Optimization: Cauchy-Schwarz Quantization Error-Bound Early Exit on Final FP32 Rerank!
        constexpr int TOP_K_EXACT = 10;
        vector<NitroCandidate> res; res.reserve(pool.size);
        float topk_buf[TOP_K_EXACT];
        int topk_cnt = 0;
        float topk_worst = 1e30f;

        for (int i = 0; i < pool.size; i++) {
            int id = pool.data[i].id();
            float approx_d = pool.data[i].v_dist;
            float pen = pool.data[i].penalty;

            if (pen == 0.0f && topk_cnt == TOP_K_EXACT) {
                // upper bound on |d_exact - d_approx| from INT7 rounding (|eps_d| <= 0.5 * inv_scale)
                const SQ8VecType& sv = sq8_vecs[id];
                float err_bound = sqrt_D * (sv.inv_sq8_scale * q_sqrt_norm + q_inv_scale * sv.sqrt_norm + 0.5f * sqrt_D * sv.inv_sq8_scale * q_inv_scale);
                if (approx_d - err_bound > topk_worst) {
                    // Mathematically IMPOSSIBLE for 'id' to enter the exact top-10 ,Skip FP32 read
                    continue;
                }
            }
            if (i + 2 < pool.size) __builtin_prefetch(&exact_fp32_vectors[(size_t)pool.data[i + 2].id() * n_DIMS], 0, 1);
            float ex_d = std::max(0.0f, sq8_vecs[id].x_sq_norm + q_sq_norm - 2.0f * exact_dot(&exact_fp32_vectors[(size_t)id * n_DIMS], q_vec));
            res.push_back({pen, ex_d, id});

            if (pen == 0.0f) {
                if (topk_cnt < TOP_K_EXACT) {
                    topk_buf[topk_cnt++] = ex_d;
                    if (topk_cnt == TOP_K_EXACT) {
                        std::sort(topk_buf, topk_buf + TOP_K_EXACT);
                        topk_worst = topk_buf[TOP_K_EXACT - 1];
                    }
                } else if (ex_d < topk_worst) {
                    topk_buf[TOP_K_EXACT - 1] = ex_d;
                    int pos = TOP_K_EXACT - 1;
                    while (pos > 0 && topk_buf[pos] < topk_buf[pos - 1]) { std::swap(topk_buf[pos], topk_buf[pos - 1]); pos--; }
                    topk_worst = topk_buf[TOP_K_EXACT - 1];
                }
            }
        }
        sort(res.begin(), res.end());
        if ((int)res.size() > L) res.resize(L);
        return {res, dist_comps};
    }

    NitroRAG_ThresholdJAG(const EngineConfig& config) : cfg(config) {
        SPATIAL_R = cfg.spatial_degree;
        size_t n = cfg.num_vectors;
        total_filesize = sizeof(Nitro_IndexHeader) + n * sizeof(NodeType);
        string sh_file = cfg.index_file + ".spatial_helper.bin";

        is_loaded = (access(cfg.index_file.c_str(), F_OK) != -1 && access(sh_file.c_str(), F_OK) != -1);

        if (is_loaded) {
            cout << "[IO] Instant-loading existing index (" << cfg.index_file << ") via MMAP..." << endl;
            fd = open(cfg.index_file.c_str(), O_RDWR);
            mapped_data = mmap(nullptr, total_filesize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            madvise(mapped_data, total_filesize, MADV_WILLNEED);
        } else {
            cout << "[IO] Cold Build: Allocating " << (total_filesize / (1024*1024)) << " MB RAM ("
                 << sizeof(NodeType) << "B/node)..." << endl;
            fd = -1;
            mapped_data = alloc_hugepage_buffer(total_filesize);
            memset(mapped_data, 0, total_filesize);
        }
        header = static_cast<Nitro_IndexHeader*>(mapped_data);
        nodes  = reinterpret_cast<NodeType*>(static_cast<char*>(mapped_data) + sizeof(Nitro_IndexHeader));

        // Allocate Huge-Page backed SoA arrays (Lossless Opt 3!)
        spatial_helper = static_cast<int32_t*>(alloc_hugepage_buffer(n * SPATIAL_R * sizeof(int32_t)));
        fast_meta      = static_cast<FastMeta16*>(alloc_hugepage_buffer(n * sizeof(FastMeta16)));
        sq8_vecs       = static_cast<SQ8VecType*>(alloc_hugepage_buffer(n * sizeof(SQ8VecType)));
        helper_degrees = new int32_t[n]();
        fast_cats16    = nullptr;
        use_packed_u8_meta = true;
        memset(spatial_helper, -1, n * SPATIAL_R * sizeof(int32_t));

        exact_filesize = n * n_DIMS * sizeof(float);
        exact_fd = open(cfg.base_vecs.c_str(), O_RDONLY);
        exact_fp32_vectors = (float*)mmap(nullptr, exact_filesize, PROT_READ, MAP_SHARED, exact_fd, 0);

        if (!is_loaded) {
            header->num_nodes = n; header->max_degree = max_degree; header->dimensions = n_DIMS;
            header->b_rng = cfg.b_rng; header->b_cat = cfg.b_cat; header->b_jnt = cfg.b_jnt;

            vector<int16_t> raw_cats(n * n_CATS);
            FILE* f_pl = fopen(cfg.base_cats.c_str(), "rb"); safe_fread(raw_cats.data(), sizeof(int16_t), n * n_CATS, f_pl, cfg.base_cats); fclose(f_pl);
            vector<float> raw_prices(n);
            FILE* f_pr = fopen(cfg.base_prices.c_str(), "rb"); safe_fread(raw_prices.data(), sizeof(float), n, f_pr, cfg.base_prices); fclose(f_pr);

            vector<double> mean_v(n_DIMS, 0.0);
            for (size_t i = 0; i < n; i++) for (int d = 0; d < n_DIMS; d++) mean_v[d] += exact_fp32_vectors[i * n_DIMS + d];
            for (int d = 0; d < n_DIMS; d++) mean_v[d] /= (double)n;
            int medoid = 0; float min_d = 1e30f;
            for (size_t i = 0; i < n; i++) {
                float d = 0; for (int k = 0; k < n_DIMS; k++) { float diff = exact_fp32_vectors[i * n_DIMS + k] - (float)mean_v[k]; d += diff * diff; }
                if (d < min_d) { min_d = d; medoid = (int)i; }
            }
            header->global_medoid_id = medoid;

            #pragma omp parallel for schedule(static, 2048)
            for (size_t i = 0; i < n; i++) {
                for (int c = 0; c < n_CATS; c++) nodes[i].categories[c] = raw_cats[i * n_CATS + c];
                for (int c = n_CATS; c < PADDED_CATS; c++) nodes[i].categories[c] = 0;
                nodes[i].price = raw_prices[i];
                nodes[i].num_neighbours = 0;
                for (int k = 0; k < max_degree; k++) nodes[i].neighbours[k] = -1;
            }
            compute_global_statistics();
            sq8_preprocessing();
            build_inverted_index_and_vantage_points();
            compute_per_node_thresholds_500_sample();
            build_spatial_helper_graph();
            build_3subgraph_jag_index(cfg.alpha_build);

            FILE* fi = fopen(cfg.index_file.c_str(), "wb"); if (fi) { fwrite(mapped_data, 1, total_filesize, fi); fclose(fi); }
            FILE* fsh = fopen(sh_file.c_str(), "wb"); if (fsh) { fwrite(spatial_helper, sizeof(int32_t), n * SPATIAL_R, fsh); fclose(fsh); }
        } else {
            FILE* fsh = fopen(sh_file.c_str(), "rb");
            safe_fread(spatial_helper, sizeof(int32_t), n * SPATIAL_R, fsh, sh_file);
            fclose(fsh);
            for (size_t i = 0; i < n; i++) { int d = 0; while (d < SPATIAL_R && spatial_helper[i * SPATIAL_R + d] >= 0) d++; helper_degrees[i] = d; }
            populate_soa_sq8_array();
            build_inverted_index_and_vantage_points();
        }
        madvise(exact_fp32_vectors, exact_filesize, MADV_WILLNEED);
        volatile float sink = 0.0f;
        for (size_t i = 0; i < n * n_DIMS; i += 1024) sink += exact_fp32_vectors[i];
        if (sink == 1234567.0f) cout << sink;
    }

    ~NitroRAG_ThresholdJAG() {
        size_t n = header->num_nodes;
        if (is_loaded) { msync(mapped_data, total_filesize, MS_SYNC); munmap(mapped_data, total_filesize); close(fd); }
        else free_hugepage_buffer(mapped_data, total_filesize);
        free_hugepage_buffer(spatial_helper, n * SPATIAL_R * sizeof(int32_t));
        free_hugepage_buffer(fast_meta, n * sizeof(FastMeta16));
        free_hugepage_buffer(sq8_vecs, n * sizeof(SQ8VecType));
        delete[] helper_degrees;
        if (fast_cats16) delete[] fast_cats16;
        munmap(exact_fp32_vectors, exact_filesize); close(exact_fd);
    }
};

template<int DIMS, int DEG, int CATS>
void run_standalone(const EngineConfig& cfg) {
    constexpr int PADDED_CATS = round_up_8(CATS);
    const size_t n = cfg.num_vectors;
    NitroRAG_ThresholdJAG<DIMS, DEG, CATS> idx(cfg);

    vector<float> queries;
    FILE* fq = fopen(cfg.query_vecs.c_str(), "rb");
    fseek(fq, 0, SEEK_END); size_t q_count = ftell(fq) / (DIMS * sizeof(float)); fseek(fq, 0, SEEK_SET);
    queries.resize(q_count * DIMS); safe_fread(queries.data(), sizeof(float), queries.size(), fq, cfg.query_vecs); fclose(fq);

    const int GT_K = 10;
    printf("\n%-9s | %-7s | %-4s | %-9s | %-8s | %-8s | %-8s | %-8s | %-7s\n",
           "Docs (N)", "Sel %", "L", "Recall@10", "QPS", "p50(ms)", "p95(ms)", "Avg DC", "RAM(MB)");
    cout << string(92, '-') << endl;

    VisitedBitset vis(n);
    FlatSearchPool pool;

    for (double pf : cfg.sweep_fracs) {
        int N_target = (int)std::round(pf * n);
        string w = cfg.dataset_name + "_" + to_string(N_target);
        string cat_path = cfg.sweep_dir + "cpp_" + w + "_cat.bin", rng_path = cfg.sweep_dir + "cpp_" + w + "_rng.bin", gt_path = cfg.sweep_dir + "cpp_" + w + "_gt.bin";
        if (access(gt_path.c_str(), F_OK) == -1) continue;

        vector<int16_t> t_cat(q_count * CATS);
        FILE* fc = fopen(cat_path.c_str(), "rb"); safe_fread(t_cat.data(), sizeof(int16_t), t_cat.size(), fc, cat_path); fclose(fc);
        vector<int32_t> f_cat(q_count * PADDED_CATS, -1);
        for (size_t q = 0; q < q_count; q++) for (int i = 0; i < CATS; i++) f_cat[q * PADDED_CATS + i] = t_cat[q * CATS + i];
        vector<float> f_rng(q_count * 4);
        FILE* fr = fopen(rng_path.c_str(), "rb"); safe_fread(f_rng.data(), sizeof(float), f_rng.size(), fr, rng_path); fclose(fr);
        vector<int> gt(q_count * GT_K);
        FILE* fgt = fopen(gt_path.c_str(), "rb"); safe_fread(gt.data(), sizeof(int), gt.size(), fgt, gt_path); fclose(fgt);

        float sel_pct = ((float)N_target / (float)n) * 100.0f;

        for (int L : cfg.L_values) {
            omp_set_num_threads(1);
            double tot_rec = 0.0; size_t tot_dc = 0;
            vector<double> lats; lats.reserve(q_count);

            for (size_t q = 0; q < std::min((size_t)20, q_count); q++) {
                idx.greedy_search_query(&queries[q * DIMS], &f_cat[q * PADDED_CATS], &f_rng[q * 4], L, vis, pool);
            }
            for (size_t q = 0; q < q_count; q++) {
                auto t1 = chrono::steady_clock::now();
                auto rn = idx.greedy_search_query(&queries[q * DIMS], &f_cat[q * PADDED_CATS], &f_rng[q * 4], L, vis, pool);
                int hits = 0, ret = 0;
                for (auto& cand : rn.first) {
                    if (cand.penalty == 0.0f) {
                        for (int k = 0; k < GT_K; k++) if (cand.id == gt[q * GT_K + k]) { hits++; break; }
                        if (++ret == GT_K) break;
                    }
                }
                auto t2 = chrono::steady_clock::now();
                lats.push_back(chrono::duration<double, std::milli>(t2 - t1).count());
                tot_rec += (double)hits / GT_K;
                tot_dc += rn.second;
            }
            double avg_ms = std::accumulate(lats.begin(), lats.end(), 0.0) / lats.size();
            printf("%-9d | %6.3f%% | %-4d | %8.2f%% | %8.1f | %8.3f | %8.3f | %-8zu | %7.1f\n",
                   N_target, sel_pct, L, (tot_rec / q_count) * 100.0,
                   1000.0 / std::max(1e-6, avg_ms), get_percentile(lats, 0.50),
                   get_percentile(lats, 0.95), tot_dc / q_count, get_process_rss_mb());
        }
        cout << string(92, '-') << endl;
    }
}

int main(int argc, char** argv) {
    EngineConfig cfg;
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "--dataset" && i + 1 < argc)             cfg.dataset_name   = argv[++i];
        else if (arg == "--index" && i + 1 < argc)          cfg.index_file     = argv[++i];
        else if (arg == "--base_vecs" && i + 1 < argc)      cfg.base_vecs      = argv[++i];
        else if (arg == "--base_cats" && i + 1 < argc)      cfg.base_cats      = argv[++i];
        else if (arg == "--base_prices" && i + 1 < argc)    cfg.base_prices    = argv[++i];
        else if (arg == "--query_vecs" && i + 1 < argc)     cfg.query_vecs     = argv[++i];
        else if (arg == "--sweep_dir" && i + 1 < argc)      cfg.sweep_dir      = argv[++i];
        else if (arg == "--num_vectors" && i + 1 < argc)    cfg.num_vectors    = stoull(argv[++i]);
        else if (arg == "--dims" && i + 1 < argc)           cfg.dims           = stoi(argv[++i]);
        else if (arg == "--num_cats" && i + 1 < argc)       cfg.num_cats       = stoi(argv[++i]);
        else if (arg == "--b_rng" && i + 1 < argc)          cfg.b_rng          = stoi(argv[++i]);
        else if (arg == "--b_cat" && i + 1 < argc)          cfg.b_cat          = stoi(argv[++i]);
        else if (arg == "--b_jnt" && i + 1 < argc)          cfg.b_jnt          = stoi(argv[++i]);
        else if (arg == "--scan_threshold" && i + 1 < argc) cfg.scan_threshold = stoi(argv[++i]);
        else if (arg == "--three_thresholds")               cfg.use_three_thresholds = true;
    }

    if (cfg.b_rng + cfg.b_cat + cfg.b_jnt != 92) {
        cerr << "ERROR: --b_rng + --b_cat + --b_jnt must sum to 92!" << endl;
        return 1;
    }
    switch (cfg.dims) {
        case 96:  run_standalone<96,  92, 7>(cfg); break;
        case 100: run_standalone<100, 92, 7>(cfg); break;
        case 128: run_standalone<128, 92, 7>(cfg); break;
        case 192: run_standalone<192, 92, 8>(cfg); break;
        default:  cerr << "Unsupported dims=" << cfg.dims << endl; return 1;
    }
    return 0;
}
