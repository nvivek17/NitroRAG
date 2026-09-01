#pragma once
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
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>
#include <omp.h>
#include <iomanip>
#include <numeric>

using namespace std;

struct alignas(64) Nitro_IndexHeader {
    size_t num_nodes;
    int max_degree;
    int dimensions;
    int global_medoid_id; 
    float global_sigma_subset;
    float global_sigma_price;
    float inv_sigma_subset;
    float inv_sigma_price;
};

template<int n_DIMS, int max_degree>
struct alignas(1024) Nitro_DiskNode {
    float vector_data[n_DIMS]; //512 
    int neighbours[max_degree]; //400      
    float price;          //4
    int num_neighbours;      //4         
    alignas(32) int32_t categories[8]; //32
};

struct NitroCandidate {
    float penalty; 
    float v_dist;   
    int id;         
    bool operator<(const NitroCandidate& other) const {
        if (std::abs(penalty - other.penalty) > 1e-2f) return penalty < other.penalty;
        return v_dist < other.v_dist;
    }
    bool operator>(const NitroCandidate& other) const {
        if (std::abs(penalty - other.penalty) > 1e-2f) return penalty > other.penalty;
        return v_dist > other.v_dist;
    }
};

struct alignas(64) PaddedLock { omp_lock_t lock; };

template <class T, class Container = std::vector<T>, class Compare = std::less<typename Container::value_type>>
class FastQueue : public std::priority_queue<T, Container, Compare> {
public:
    void clear() { this->c.clear(); }
    void reserve(size_t n) { this->c.reserve(n); }
    const Container& get_container() const { return this->c; }
};

struct ThreadWorkspace {
    vector<uint32_t> visited;
    uint32_t query_id;
    
    FastQueue<NitroCandidate, vector<NitroCandidate>, greater<NitroCandidate>> mh_sp, mh_cat, mh_rng, mh_jnt;
    FastQueue<NitroCandidate, vector<NitroCandidate>, less<NitroCandidate>> tl_sp, tl_cat, tl_rng, tl_jnt;
    
    vector<int> all_visited;
    
    ThreadWorkspace(size_t n) : visited(n, 0), query_id(0) {
        mh_sp.reserve(500); tl_sp.reserve(500);
        mh_cat.reserve(500); tl_cat.reserve(500);
        mh_rng.reserve(500); tl_rng.reserve(500);
        mh_jnt.reserve(500); tl_jnt.reserve(500);
        all_visited.reserve(2000);
    }
    
    void reset() {
        query_id++;
        mh_sp.clear(); tl_sp.clear();
        mh_cat.clear(); tl_cat.clear();
        mh_rng.clear(); tl_rng.clear();
        mh_jnt.clear(); tl_jnt.clear();
        all_visited.clear();
    }
};
struct alignas(32) PaddedQueryCats {
    int32_t cats[8];
};

template<int n_DIMS, int max_degree>
class NitroRAG_Vamana {
private:
    int fd;
    size_t total_filesize;
    void* mapped_data;

public:
    Nitro_IndexHeader* header;
    Nitro_DiskNode<n_DIMS, max_degree>* nodes;

    inline float l2_distance(const float* v1, const float* v2) const {
        __m256 sum0 = _mm256_setzero_ps();
        __m256 sum1 = _mm256_setzero_ps();
        __m256 sum2 = _mm256_setzero_ps();
        __m256 sum3 = _mm256_setzero_ps();

        for(int i = 0; i < n_DIMS; i += 32) {
            __m256 d0 = _mm256_sub_ps(_mm256_load_ps(v1 + i), _mm256_load_ps(v2 + i));
            __m256 d1 = _mm256_sub_ps(_mm256_load_ps(v1 + i + 8), _mm256_load_ps(v2 + i + 8));
            __m256 d2 = _mm256_sub_ps(_mm256_load_ps(v1 + i + 16), _mm256_load_ps(v2 + i + 16));
            __m256 d3 = _mm256_sub_ps(_mm256_load_ps(v1 + i + 24), _mm256_load_ps(v2 + i + 24));
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);
            sum2 = _mm256_fmadd_ps(d2, d2, sum2);
            sum3 = _mm256_fmadd_ps(d3, d3, sum3);
        }
        sum0 = _mm256_add_ps(sum0, sum1);
        sum2 = _mm256_add_ps(sum2, sum3);
        sum0 = _mm256_add_ps(sum0, sum2);

        __m128 vlow = _mm256_castps256_ps128(sum0);
        __m128 vhigh = _mm256_extractf128_ps(sum0, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        __m128 shuf = _mm_movehdup_ps(vlow);
        __m128 sums = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        return _mm_cvtss_f32(sums);
    }

   inline float get_cat_penalty(const int32_t* cat_p, const int32_t* cat_q) const {
        __m256i p = _mm256_load_si256((const __m256i*)cat_p);
        __m256i q = _mm256_load_si256((const __m256i*)cat_q);        
        __m256i cmp = _mm256_cmpeq_epi32(p, q);
        int match_mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        int mismatch = 8 - __builtin_popcount(match_mask);
        return mismatch * header->inv_sigma_subset;
    }

    inline float get_rng_penalty(float price_p, float price_q) const {
        return std::abs(price_p - price_q) * header->inv_sigma_price;
    }

   inline float get_query_penalty(const int32_t* node_cats, float n_price, const int32_t* q_cats, const float* q_rng) const {
        __m256i n_c = _mm256_load_si256((const __m256i*)node_cats);
        __m256i q_c = _mm256_load_si256((const __m256i*)q_cats);
        __m256i eq_mask = _mm256_cmpeq_epi32(n_c, q_c);
        __m256i wildcard = _mm256_set1_epi32(-1);
        __m256i ignore_mask = _mm256_cmpeq_epi32(q_c, wildcard);        
        __m256i valid_mask = _mm256_or_si256(eq_mask, ignore_mask);        
        int match_mask = _mm256_movemask_ps(_mm256_castsi256_ps(valid_mask));
        int mismatch = 8 - __builtin_popcount(match_mask);
        float pen_sub = mismatch * header->inv_sigma_subset;
        
        float pen_rng = 0.0f;
        if (q_rng[0] != -1.0f) {
            if (n_price < q_rng[0]) pen_rng = (q_rng[0] - n_price) * header->inv_sigma_price;
            else if (n_price > q_rng[1]) pen_rng = (n_price - q_rng[1]) * header->inv_sigma_price;
        }        
        return pen_sub + pen_rng;
    }

    void compute_global_statistics() {
        size_t n = header->num_nodes;
        double total_sum_cat = 0.0, total_sq_cat = 0.0;
        double total_sum_prc = 0.0, total_sq_prc = 0.0;
        
        mt19937 rng(42);
        uniform_int_distribution<int> dist(0, n - 1);

        for (int i = 0; i < 50000; i++) {
            int id1 = dist(rng);
            int id2 = dist(rng);
            double dist_cat = 0;
            for(int j=0; j<7; j++) if(nodes[id1].categories[j] != nodes[id2].categories[j]) dist_cat += 1.0;
            total_sum_cat += dist_cat; total_sq_cat += (dist_cat * dist_cat);
            
            double dist_prc = std::abs(nodes[id1].price - nodes[id2].price);
            total_sum_prc += dist_prc; total_sq_prc += (dist_prc * dist_prc);
        }
        
        header->global_sigma_subset = sqrt(max(0.0, (total_sq_cat / 50000.0) - pow(total_sum_cat / 50000.0, 2)));
        header->global_sigma_price = sqrt(max(0.0, (total_sq_prc / 50000.0) - pow(total_sum_prc / 50000.0, 2)));

        if (header->global_sigma_subset < 1e-6f) header->global_sigma_subset = 1.0f;
        if (header->global_sigma_price < 1e-6f) header->global_sigma_price = 1.0f;
        
        header->inv_sigma_subset = 1.0f / header->global_sigma_subset;
        header->inv_sigma_price = 1.0f / header->global_sigma_price;
    }

    void greedy_search_build(int start_node, const float* q_vec, const int32_t* q_cats, float q_price, int L1,int L2,int L3,int L4, ThreadWorkspace& ws) {
        ws.reset(); 
        
        float start_vdist = l2_distance(nodes[start_node].vector_data, q_vec);
        float p_cat = get_cat_penalty(nodes[start_node].categories, q_cats);
        float p_rng = get_rng_penalty(nodes[start_node].price, q_price);
        float p_jnt =p_cat + p_rng;
        
        // Seed all 4 lanes
        ws.mh_sp.push({0.0f, start_vdist, start_node}); ws.tl_sp.push({0.0f, start_vdist, start_node});
        ws.mh_cat.push({p_cat, start_vdist, start_node}); ws.tl_cat.push({p_cat, start_vdist, start_node});
        ws.mh_rng.push({p_rng, start_vdist, start_node}); ws.tl_rng.push({p_rng, start_vdist, start_node});
        ws.mh_jnt.push({p_jnt, start_vdist, start_node}); ws.tl_jnt.push({p_jnt, start_vdist, start_node});
        
        ws.visited[start_node] = ws.query_id;
        ws.all_visited.push_back(start_node);
        
        while(true) {
            bool active = false;
            int curr_nodes[4] = {-1, -1, -1, -1};
            
            // Pop the best candidate from each of the 4 independent lanes
            if(!ws.mh_sp.empty() && !(ws.mh_sp.top() > ws.tl_sp.top())) { curr_nodes[0] = ws.mh_sp.top().id; ws.mh_sp.pop(); active = true; }
            if(!ws.mh_cat.empty() && !(ws.mh_cat.top() > ws.tl_cat.top())) { curr_nodes[1] = ws.mh_cat.top().id; ws.mh_cat.pop(); active = true; }
            if(!ws.mh_rng.empty() && !(ws.mh_rng.top() > ws.tl_rng.top())) { curr_nodes[2] = ws.mh_rng.top().id; ws.mh_rng.pop(); active = true; }
            if(!ws.mh_jnt.empty() && !(ws.mh_jnt.top() > ws.tl_jnt.top())) { curr_nodes[3] = ws.mh_jnt.top().id; ws.mh_jnt.pop(); active = true; }
            
            if (!active) break; // All 4 lanes have reached their local minima!
            
            for(int m = 0; m < 4; m++) {
                if (curr_nodes[m] == -1) continue;
                
                const auto& curr_node = nodes[curr_nodes[m]];
                for(int i = 0; i < curr_node.num_neighbours; i++){
                    if (i + 2 < curr_node.num_neighbours) __builtin_prefetch(&nodes[curr_node.neighbours[i+2]], 0, 3);
                    
                    int neighbor = curr_node.neighbours[i];
                    if(ws.visited[neighbor] == ws.query_id) continue;
                    ws.visited[neighbor] = ws.query_id;
                    ws.all_visited.push_back(neighbor); 
                    
                    float p_cat = get_cat_penalty(nodes[neighbor].categories, q_cats);
                    float p_rng = get_rng_penalty(nodes[neighbor].price, q_price);
                    float p_jnt = p_cat + p_rng;
                    
                    __builtin_prefetch(&nodes[neighbor].vector_data[0], 0, 3);
                    float v_dist = l2_distance(nodes[neighbor].vector_data, q_vec); 

                    NitroCandidate c_sp = {0.0f, v_dist, neighbor};
                    if(ws.tl_sp.size() < (size_t)L1 || ws.tl_sp.top() > c_sp){
                        ws.mh_sp.push(c_sp); ws.tl_sp.push(c_sp);
                        if(ws.tl_sp.size() > (size_t)L1) ws.tl_sp.pop();
                    }
                    
                    NitroCandidate c_cat = {p_cat, v_dist, neighbor};
                    if(ws.tl_cat.size() < (size_t)L2 || ws.tl_cat.top() > c_cat){
                        ws.mh_cat.push(c_cat); ws.tl_cat.push(c_cat);
                        if(ws.tl_cat.size() > (size_t)L2) ws.tl_cat.pop();
                    }
                    
                    NitroCandidate c_rng = {p_rng, v_dist, neighbor};
                    if(ws.tl_rng.size() < (size_t)L3 || ws.tl_rng.top() > c_rng){
                        ws.mh_rng.push(c_rng); ws.tl_rng.push(c_rng);
                        if(ws.tl_rng.size() > (size_t)L3) ws.tl_rng.pop();
                    }
                    
                    NitroCandidate c_jnt = {p_jnt, v_dist, neighbor};
                    if(ws.tl_jnt.size() < (size_t)L4 || ws.tl_jnt.top() > c_jnt){
                        ws.mh_jnt.push(c_jnt); ws.tl_jnt.push(c_jnt);
                        if(ws.tl_jnt.size() > (size_t)L4) ws.tl_jnt.pop();
                    }
                }
            }
        }
    }

    pair<vector<NitroCandidate>, vector<int>> greedy_search_query(const float* q_vec, const int32_t* q_cats, const float* q_rng, int L, vector<uint32_t>& visited, uint32_t& query_id) {
        query_id++; 
        priority_queue<NitroCandidate, vector<NitroCandidate>, greater<NitroCandidate>> min_heap;
        priority_queue<NitroCandidate> top_L;
        vector<int> all_visited;
        
        int start_node = header->global_medoid_id;
        float start_vdist = l2_distance(nodes[start_node].vector_data, q_vec);
        float start_pen = get_query_penalty(nodes[start_node].categories, nodes[start_node].price, q_cats, q_rng);
        
        NitroCandidate start_cand = {start_pen, start_vdist, start_node};
        min_heap.push(start_cand);
        top_L.push(start_cand);
        visited[start_node] = query_id;
        all_visited.push_back(start_node);
        
        while(!min_heap.empty()){
            NitroCandidate curr = min_heap.top(); 
            min_heap.pop();
            if(top_L.size() == (size_t)L && curr > top_L.top()) break;
            
            const auto& curr_node = nodes[curr.id];
            for(int i = 0; i < curr_node.num_neighbours; i++){
                if (i + 2 < curr_node.num_neighbours) __builtin_prefetch(&nodes[curr_node.neighbours[i+2]].categories[0], 0, 3);

                int neighbor = curr_node.neighbours[i];
                if(visited[neighbor] == query_id) continue;
                visited[neighbor] = query_id;
                all_visited.push_back(neighbor);
                
                float pen = get_query_penalty(nodes[neighbor].categories, nodes[neighbor].price, q_cats, q_rng);
                if (top_L.size() == (size_t)L && (pen - top_L.top().penalty > 1e-2f)) continue; 
                
                __builtin_prefetch(&nodes[neighbor].vector_data[0], 0, 3);
                float v_dist = l2_distance(nodes[neighbor].vector_data, q_vec);
                NitroCandidate n_cand = {pen, v_dist, neighbor};
                
                if(top_L.size() < (size_t)L || top_L.top() > n_cand){
                    min_heap.push(n_cand); top_L.push(n_cand);
                    if(top_L.size() > (size_t)L) top_L.pop();
                }
            }
        }
        vector<NitroCandidate> results;
        while(!top_L.empty()){ results.push_back(top_L.top()); top_L.pop(); }
        reverse(results.begin(), results.end()); 
        return {results, all_visited};
    }

    void robust_prune(int p, vector<int>& V, float alpha, int R) {
        int budget_CAT = 21;
        int budget_RNG = 21;  
        int budget_VECTOR = 21; 
        int budget_JOINT = R - budget_CAT - budget_RNG - budget_VECTOR; // 37
        
        vector<int> candidate_set = V;
        for(int i = 0; i < nodes[p].num_neighbours; i++) candidate_set.push_back(nodes[p].neighbours[i]);
        sort(candidate_set.begin(), candidate_set.end());
        candidate_set.erase(unique(candidate_set.begin(), candidate_set.end()), candidate_set.end());

        vector<int> final_neighbours;
        final_neighbours.reserve(R);
        float alpha_sq = alpha * alpha;

        vector<float> precomputed_vdist(candidate_set.size(), 0.0f);
        for(size_t idx = 0; idx < candidate_set.size(); idx++) {
            if(candidate_set[idx] == p) continue;
            precomputed_vdist[idx] = l2_distance(nodes[p].vector_data, nodes[candidate_set[idx]].vector_data);
        }
        
        int budgets[4] = {budget_JOINT, budget_CAT, budget_RNG, budget_VECTOR};
        int modes[4] = {3, 1, 2, 0}; 

        for (int m_idx = 0; m_idx < 4; m_idx++) {
            int current_mode = modes[m_idx];
            int budget = budgets[m_idx];
            if (budget <= 0) continue;

            vector<NitroCandidate> cands;
            for(size_t idx = 0; idx < candidate_set.size(); idx++) {
                int v = candidate_set[idx];
                if(v == p) continue;
                
                float pen = 0.0f;
                if (current_mode == 0) pen = 0.0f;
                else if (current_mode == 1) pen = get_cat_penalty(nodes[p].categories, nodes[v].categories);
                else if (current_mode == 2) pen = get_rng_penalty(nodes[p].price, nodes[v].price);
                else pen = get_cat_penalty(nodes[p].categories, nodes[v].categories) + get_rng_penalty(nodes[p].price, nodes[v].price);
                
                cands.push_back({pen, precomputed_vdist[idx], v});
            }
            sort(cands.begin(), cands.end());
            
            vector<int> lane_edges;
            for(auto& curr : cands) {
                if(lane_edges.size() == (size_t)budget) break;            
                if(find(final_neighbours.begin(), final_neighbours.end(), curr.id) != final_neighbours.end()) continue;
                
                bool keep = true;
                float limit = alpha_sq * curr.v_dist;
                for(int v : lane_edges) {
                    float v_to_curr_pen = 0.0f;
                    if (current_mode == 1) v_to_curr_pen = get_cat_penalty(nodes[v].categories, nodes[curr.id].categories);
                    else if (current_mode == 2) v_to_curr_pen = get_rng_penalty(nodes[v].price, nodes[curr.id].price);
                    else if (current_mode == 3) v_to_curr_pen = get_cat_penalty(nodes[v].categories, nodes[curr.id].categories) + get_rng_penalty(nodes[v].price, nodes[curr.id].price);

                    if (v_to_curr_pen <= curr.penalty && l2_distance(nodes[v].vector_data, nodes[curr.id].vector_data) <= limit) {
                        keep = false; break;
                    }
                }
                if(keep) { lane_edges.push_back(curr.id); final_neighbours.push_back(curr.id); }
            }
        }
        
        nodes[p].num_neighbours = min((int)final_neighbours.size(), R);
        for(int i = 0; i < nodes[p].num_neighbours; i++) nodes[p].neighbours[i] = final_neighbours[i];
    }

    void build_index(float alpha) {
        size_t n = header->num_nodes;
        PaddedLock* node_locks = new PaddedLock[n];
        for(size_t i = 0; i < n; i++) omp_init_lock(&node_locks[i].lock);

        vector<int> order(n); iota(order.begin(), order.end(), 0);
        mt19937 rng(42); shuffle(order.begin(), order.end(), rng);

        for(float curr_alpha : {1.0f, alpha}) {
            cout << "Multiplexed graph pass (Alpha: " << curr_alpha << ") " << flush;
            int build_L = (curr_alpha == 1.0f) ? 40 : 60;

            #pragma omp parallel
            {
                ThreadWorkspace ws(n); 

                #pragma omp for schedule(dynamic, 128)
                for(size_t iter = 0; iter < n; iter++){
                    int i = order[iter];
                    
                    greedy_search_build(header->global_medoid_id, nodes[i].vector_data, nodes[i].categories, nodes[i].price, build_L,build_L,0.75*build_L,1.5*build_L,ws);

                    omp_set_lock(&node_locks[i].lock);
                    robust_prune(i, ws.all_visited, curr_alpha, header->max_degree);
                    vector<int> c_neigh(nodes[i].neighbours, nodes[i].neighbours + nodes[i].num_neighbours);
                    omp_unset_lock(&node_locks[i].lock); 
                    
                    for(int neighbor : c_neigh){
                        omp_set_lock(&node_locks[neighbor].lock);
                        bool exists = false;
                        for(int k=0; k<nodes[neighbor].num_neighbours; k++) if(nodes[neighbor].neighbours[k] == i) exists = true;
                        if(!exists){
                            if(nodes[neighbor].num_neighbours < header->max_degree){
                                nodes[neighbor].neighbours[nodes[neighbor].num_neighbours++] = i;
                            } else {
                                vector<int> cands = {i};
                                robust_prune(neighbor, cands, curr_alpha, header->max_degree);
                            }
                        }
                        omp_unset_lock(&node_locks[neighbor].lock);
                    }
                }
            }
            cout << "...Done!" << endl;
        }
        for(size_t i = 0; i < n; i++) omp_destroy_lock(&node_locks[i].lock);
        delete[] node_locks;
    }

    NitroRAG_Vamana(string filename, size_t n, int medoid){
        fd = open(filename.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if(fd < 0) { cerr << "Failed to open index file." << endl; exit(1); }
        total_filesize = sizeof(Nitro_IndexHeader) + (n * sizeof(Nitro_DiskNode<n_DIMS, max_degree>));
        if(ftruncate(fd, total_filesize) != 0) { perror("ftruncate failed"); exit(1); }
        mapped_data = mmap(nullptr, total_filesize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        madvise(mapped_data, total_filesize, MADV_RANDOM);
        header = static_cast<Nitro_IndexHeader*>(mapped_data);
        nodes = reinterpret_cast<Nitro_DiskNode<n_DIMS, max_degree>*>(static_cast<char*>(mapped_data) + sizeof(Nitro_IndexHeader));
        header->num_nodes = n; header->max_degree = max_degree; header->dimensions = n_DIMS; header->global_medoid_id = medoid; 
    }
    ~NitroRAG_Vamana(){
         msync(mapped_data, total_filesize, MS_SYNC); munmap(mapped_data, total_filesize); close(fd);
         }
};

auto safe_fread = [](void* ptr, size_t size, size_t count, FILE* stream, const string& name) {
    size_t read_count = fread(ptr, size, count, stream);
    if (read_count != count) { cerr << "Error reading file: " << name << endl; exit(1); }
};

double get_percentile(vector<double>& v, double p) {
    if(v.empty()) return 0.0;
    vector<double> copy = v;
    sort(copy.begin(), copy.end());
    int idx = (int)(p * copy.size());
    return copy[min(idx, (int)copy.size() - 1)];
}

int main() {
    cout << "\n=======================================================" << endl;
    cout << "   NitroRAG: 4-WAY LANE INDEX BUILD & FINE SWEEP BENCHMARKING     " << endl;
    cout << "=======================================================\n" << endl;

    const int num_vectors = 1000000;
    const int n_DIMS = 96;

    // ---------------------------------------------------------
    // PHASE 1: Building INDEX
    // ---------------------------------------------------------
    cout << "1. Loading Base Vectors, Categories, and Prices..." << endl;
    vector<float> base_vectors(num_vectors * n_DIMS);
    FILE* f_vec = fopen("cpp_base_vectors.bin", "rb");
    if(!f_vec) { cerr << "Failed to open cpp_base_vectors.bin" << endl; exit(1); }
    safe_fread(base_vectors.data(), sizeof(float), num_vectors * n_DIMS, f_vec, "cpp_base_vectors.bin");
    fclose(f_vec);

    vector<int16_t> base_payloads_raw(num_vectors * 7);
    FILE* f_pl = fopen("cpp_base_payloads.bin", "rb");
    if(!f_pl) { cerr << "Failed to open cpp_base_payloads.bin" << endl; exit(1); }
    safe_fread(base_payloads_raw.data(), sizeof(int16_t), num_vectors * 7, f_pl, "cpp_base_payloads.bin");
    fclose(f_pl);

    vector<float> base_prices(num_vectors);
    FILE* f_pr = fopen("cpp_base_prices.bin", "rb");
    if(!f_pr) { cerr << "Failed to open cpp_base_prices.bin" << endl; exit(1); }
    safe_fread(base_prices.data(), sizeof(float), num_vectors, f_pr, "cpp_base_prices.bin");
    fclose(f_pr);

    cout << "2. Finding Medoid..." << endl;
    vector<double> mean_vec(n_DIMS, 0.0);
    for (int i = 0; i < num_vectors; i++) {
        for (int d = 0; d < n_DIMS; d++) {
            mean_vec[d] += base_vectors[i * n_DIMS + d];
        }
    }
    for (int d = 0; d < n_DIMS; d++) mean_vec[d] /= num_vectors;

    int global_medoid_id = 0; 
    float min_d = 1e30f;
    for (int i = 0; i < num_vectors; i++) {
        float d = 0;
        for (int k = 0; k < n_DIMS; k++) {
            float diff = base_vectors[i * n_DIMS + k] - mean_vec[k];
            d += diff * diff;
        }
        if (d < min_d) { min_d = d; global_medoid_id = i; }
    }

    cout << "3. Building NitroRAG JAG Index (R=100)..." << endl;
 
    NitroRAG_Vamana<96, 100> nitro_index("nitro_boundary_bench.bin", num_vectors, global_medoid_id);
    
    #pragma omp parallel for
    for(int i = 0; i < num_vectors; i++) {
        for(int d = 0; d < n_DIMS; d++) {
            nitro_index.nodes[i].vector_data[d] = base_vectors[i * n_DIMS + d];
        }
        for(int c = 0; c < 7; c++) {
            nitro_index.nodes[i].categories[c] = base_payloads_raw[i * 7 + c];
        }
        nitro_index.nodes[i].categories[7] = 0; 
        nitro_index.nodes[i].price = base_prices[i];
        nitro_index.nodes[i].num_neighbours = 0;
    }
    
    nitro_index.compute_global_statistics();
    
    auto start_n = chrono::steady_clock::now();
    nitro_index.build_index(1.2f);
    cout << "-> Build Time: " << chrono::duration<double>(chrono::steady_clock::now() - start_n).count() << "s\n\n";

    // ---------------------------------------------------------
    // PHASE 2: BENCHMARKING  SWEEP
    // ---------------------------------------------------------
    cout << "4. Running Fine-Grained Selectivity Sweep..." << endl;

    vector<int> N_targets = {45000, 20000, 10000, 5000, 2000, 1000, 500, 200, 100, 50, 20};
    vector<int> L_values = {64, 128, 256, 512, 1024}; // L values expanded to 1024
    const int GT_K = 10;

    printf("\n%-10s | %-8s | %-4s | %-8s | %-8s | %-8s\n", "Docs (N)", "Sel %", "L", "Recall", "Avg (ms)", "p50 (ms)");
    cout << string(65, '-') << endl;

    omp_set_num_threads(1); 

    // Load queries
    vector<float> queries;
    FILE* fq = fopen("cpp_mixed_queries.bin", "rb"); 
    if(!fq) { cerr << "Could not find cpp_mixed_queries.bin!" << endl; exit(1); }
    fseek(fq, 0, SEEK_END); size_t q_count = ftell(fq) / (n_DIMS * sizeof(float)); fseek(fq, 0, SEEK_SET);
    queries.resize(q_count * n_DIMS); 
    safe_fread(queries.data(), sizeof(float), queries.size(), fq, "cpp_mixed_queries.bin"); 
    fclose(fq);

    for(int N : N_targets) {
        string w = "Sweep_" + to_string(N);
        float sel_pct = (N / 1000000.0f) * 100.0f;
        char sel_str[16];
        snprintf(sel_str, sizeof(sel_str), "%.3f%%", sel_pct);
        
        vector<int16_t> temp_filters_cat(q_count * 7);
        FILE* fc = fopen(("cpp_" + w + "_cat.bin").c_str(), "rb");
        safe_fread(temp_filters_cat.data(), sizeof(int16_t), temp_filters_cat.size(), fc, w + "_cat"); 
        fclose(fc);

        vector<PaddedQueryCats> filters_cat(q_count);
        for(size_t q = 0; q < q_count; q++) {
            for(int i = 0; i < 7; i++) filters_cat[q].cats[i] = temp_filters_cat[q * 7 + i];
            filters_cat[q].cats[7] = -1; // Wildcard
        }

        vector<float> filters_rng(q_count * 4); 
        FILE* fr = fopen(("cpp_" + w + "_rng.bin").c_str(), "rb");
        safe_fread(filters_rng.data(), sizeof(float), filters_rng.size(), fr, w + "_rng"); 
        fclose(fr);
        
        vector<int> gt(q_count * GT_K);
        FILE* fgt = fopen(("cpp_" + w + "_gt.bin").c_str(), "rb");
        safe_fread(gt.data(), sizeof(int), gt.size(), fgt, w + "_gt"); 
        fclose(fgt);

        for(int L : L_values) {
            double total_recall = 0;
            vector<double> latencies;
            latencies.reserve(q_count);
            
            vector<uint32_t> vis(num_vectors, 0);
            uint32_t q_id = 0;

            // Warmup loop (to prevent SSD page-fault artifacts in our latency metrics)
            for(size_t q = 0; q < 20; q++) {
                nitro_index.greedy_search_query(&queries[q * n_DIMS], filters_cat[q].cats, &filters_rng[q * 4], L, vis, q_id);
            }

            // Timed Execution
            for(size_t q = 0; q < q_count; q++) {
                auto t1 = chrono::steady_clock::now();
                auto rn = nitro_index.greedy_search_query(&queries[q * n_DIMS], filters_cat[q].cats, &filters_rng[q * 4], L, vis, q_id);
                
                int hits = 0, retrieved = 0;
                for(auto& cand : rn.first) {
                    if (cand.penalty <= 1e-5f) { 
                        for(int k=0; k<GT_K; k++) {
                            if(cand.id == gt[q * GT_K + k]) { hits++; break; }
                        }
                        if(++retrieved == GT_K) break;
                    }
                }
                auto t2 = chrono::steady_clock::now();
                
                latencies.push_back(chrono::duration<double, std::milli>(t2 - t1).count());
                total_recall += (double)hits / GT_K;
            }

            double avg_rec = (total_recall / q_count) * 100.0;
            double p50 = get_percentile(latencies, 0.50);
            double avg = std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();

            printf("%-10d | %-8s | %-4d | %-7.2f%% | %-8.3f | %-8.3f\n", N, sel_str, L, avg_rec, avg, p50);
        }
        cout << string(65, '-') << endl;
    }
    
    return 0;
}
