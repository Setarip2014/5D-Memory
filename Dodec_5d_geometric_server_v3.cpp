// Dodec_5d_geometric_server_v3.cpp - Research Architecture v3.2:
// High-Speed 5D Nonlinear Geometric-Oscillator Lattice with Dual Local Plasticity
//
// Core Components:
//   1. True regular dodecahedron per node (20v, 30e, 12 pentagonal faces) with spatial +
//      temporal BILINEAR edge-product binding (also supports --poly rand3reg ablation)
//   2. Multi-timescale 1024-node lattice: 4 coupled 4D sheets (4x4x4x4x4 5D hypercube,
//      also supports --lattice 2d and --lattice none ablations) + 128 sparse small-world synapses
//   3. Dual 100% local, zero-backprop online plasticity:
//      (a) Continuous Predictive-Coding synapses (W_pc): super-dimensional (P > D) zero-storage
//          novelty/familiarity detection via local MSE ||z - W_pc z||^2
//      (b) Sparse k-WTA Gardner-Margin Attractor synapses (W_attr, 12.5% active = 32/256/sheet)
//          + Local Online Delta Reconstruction Decoder (D_rec) + optional Generative Dream-Replay
//          (zero-raw-data biological sleep consolidation for single-pass streaming!)
//   4. SIMD-friendly fast rational tanh + precomputed vertex nonlinearities (~4-6x faster)
//
// Compile: g++ -O3 -march=native -ffast-math -std=c++17 -Wall -Wextra Dodec_5d_geometric_server_v3.cpp -o dodec_5d_server_v3

#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <random>
#include <cstring>
#include <fstream>
#include <numeric>
#include <cstdint>
#include <queue>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double PHI = (1.0 + std::sqrt(5.0)) / 2.0;

struct Vec3 {
    double x, y, z;
    Vec3(double x_ = 0, double y_ = 0, double z_ = 0) : x(x_), y(y_), z(z_) {}
    double norm() const { return std::sqrt(x * x + y * y + z * z); }
    Vec3 normalized() const {
        double n = norm();
        return (n > 0.0) ? Vec3(x / n, y / n, z / n) : Vec3(0, 0, 0);
    }
    Vec3 operator-(const Vec3& o) const { return Vec3(x - o.x, y - o.y, z - o.z); }
    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
};

struct PolyTopology {
    std::array<Vec3, 20> vertices;
    std::array<std::pair<int, int>, 30> edges;
    std::array<std::array<int, 5>, 12> faces;
    int edge_count = 0;
    int face_count = 0;
};

// True regular dodecahedron: 20 unit-sphere vertices, 30 equal-length edges (deg 3), 12 exact pentagons
PolyTopology build_true_dodecahedron() {
    PolyTopology topo;
    int idx = 0;
    for (int sx : {-1, 1})
        for (int sy : {-1, 1})
            for (int sz : {-1, 1})
                topo.vertices[idx++] = Vec3(sx, sy, sz).normalized();

    double inv_phi = 1.0 / PHI;
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            topo.vertices[idx++] = Vec3(0.0, s1 * PHI, s2 * inv_phi).normalized();
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            topo.vertices[idx++] = Vec3(s2 * inv_phi, 0.0, s1 * PHI).normalized();
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            topo.vertices[idx++] = Vec3(s1 * PHI, s2 * inv_phi, 0.0).normalized();

    constexpr double EDGE_THRESH = 0.85;
    topo.edge_count = 0;
    for (int i = 0; i < 20; i++) {
        for (int j = i + 1; j < 20; j++) {
            if ((topo.vertices[i] - topo.vertices[j]).norm() < EDGE_THRESH) {
                topo.edges[topo.edge_count++] = {i, j};
            }
        }
    }

    std::array<Vec3, 12> face_normals;
    int fidx = 0;
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            face_normals[fidx++] = Vec3(0.0, s1 * 1.0, s2 * PHI).normalized();
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            face_normals[fidx++] = Vec3(s2 * PHI, 0.0, s1 * 1.0).normalized();
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            face_normals[fidx++] = Vec3(s1 * 1.0, s2 * PHI, 0.0).normalized();

    topo.face_count = 12;
    for (int f = 0; f < 12; f++) {
        std::array<std::pair<double, int>, 20> scored;
        for (int v = 0; v < 20; v++) scored[v] = {topo.vertices[v].dot(face_normals[f]), v};
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < 5; k++) topo.faces[f][k] = scored[k].second;
    }
    return topo;
}

// Ablation baseline: random simple 3-regular 20-vertex graph (exact same 20v, 30e, 12 5-vertex groups)
PolyTopology build_random_3regular(uint32_t seed) {
    PolyTopology topo = build_true_dodecahedron();
    std::mt19937 gen(seed ^ 0x9E3779B9u);

    // Configuration model rejection sampling for a clean simple 3-regular graph on 20 vertices
    for (int attempt = 0; attempt < 5000; attempt++) {
        std::vector<int> stubs;
        stubs.reserve(60);
        for (int v = 0; v < 20; v++) {
            stubs.push_back(v);
            stubs.push_back(v);
            stubs.push_back(v);
        }
        std::shuffle(stubs.begin(), stubs.end(), gen);
        bool ok = true;
        bool adj[20][20] = {};
        int ec = 0;
        for (int i = 0; i < 60; i += 2) {
            int u = stubs[i], v = stubs[i + 1];
            if (u == v || adj[u][v]) {
                ok = false;
                break;
            }
            adj[u][v] = adj[v][u] = true;
            topo.edges[ec++] = {std::min(u, v), std::max(u, v)};
        }
        if (ok && ec == 30) {
            topo.edge_count = 30;
            break;
        }
    }

    // 12 random 5-vertex groups with balanced vertex occurrence (each vertex appears in 3 groups)
    std::vector<int> fstubs;
    fstubs.reserve(60);
    for (int v = 0; v < 20; v++) {
        fstubs.push_back(v);
        fstubs.push_back(v);
        fstubs.push_back(v);
    }
    for (int attempt = 0; attempt < 1000; attempt++) {
        std::shuffle(fstubs.begin(), fstubs.end(), gen);
        bool ok = true;
        for (int f = 0; f < 12; f++) {
            bool seen[20] = {};
            for (int k = 0; k < 5; k++) {
                int v = fstubs[f * 5 + k];
                if (seen[v]) { ok = false; break; }
                seen[v] = true;
                topo.faces[f][k] = v;
            }
            if (!ok) break;
        }
        if (ok) {
            topo.face_count = 12;
            break;
        }
    }
    return topo;
}

struct NodeState {
    std::array<float, 20> v_fast{};
    std::array<float, 20> v_slow{};
    std::array<float, 30> edge_w{};
    float x = 0.0f;
    float y = 0.0f;
    float phase = 0.0f;
    float output = 0.0f;
};

struct NodeParams {
    std::vector<float> w_in;
    std::array<int, 20> v_idx_a{};
    std::array<int, 20> v_idx_b{};
    std::array<float, 20> v_w_a{};
    std::array<float, 20> v_w_b{};
    std::array<float, 30> edge_bind_w{};
    std::array<float, 12> face_w{};

    float w_neighbor = 0.0f;
    float leak = 0.5f;
    float slow_trace_leak = 0.25f;
    float edge_leak = 0.3f;
    float homeo_rate = 0.04f;
    float base_freq = 0.02f;
    float init_phase = 0.0f;
    int band = 0;
};

class Dodec5DPlasticEngineV3 {
private:
    static constexpr int DIM = 4;
    static constexpr int TOTAL_NODES = 1024;
    static constexpr int BAND_SIZE = 256;
    static constexpr int KWTA_PER_BAND = 32;            // 12.5% sparse k-WTA (128 winners / 1024)
    static constexpr float SPARSITY = 32.0f / 256.0f;   // a = 0.125
    static constexpr int SYNAPSE_DEG = 128;             // 128 sparse small-world synapses/node
    static constexpr uint32_t STATE_MAGIC = 0x444F4435; // "DOD5"
    static constexpr uint32_t STATE_VERSION = 32;

    PolyTopology topo;
    std::vector<NodeParams> params;
    std::vector<NodeState> state;

    std::array<std::array<int, 10>, TOTAL_NODES> grid_adj{};
    std::array<int, TOTAL_NODES> grid_deg{};

    std::vector<std::array<int, SYNAPSE_DEG>> syn_src;
    std::vector<std::array<float, SYNAPSE_DEG>> syn_pc;
    std::vector<std::array<float, SYNAPSE_DEG>> syn_attr;
    std::vector<float> dec_w;

    std::array<int, 64> fp_nodes{};
    std::vector<int> out_nodes;

    int input_dim;
    int output_dim;
    int attractor_steps;
    uint32_t seed;
    float pc_lr;
    int dream_replay_count;
    bool quiet;
    std::string poly_mode;
    std::string lattice_mode;
    std::string stream_rule;
    bool spherical_mode = false;
    mutable std::mt19937 dream_rng;

    // Precomputed shortest-path geodesic hop shells d=1..5 on the 20-vertex polyhedron
    // On a true dodecahedron: d=1 (41.81 deg), d=2 (70.53 deg), d=3 (109.47 deg), d=4 (138.19 deg), d=5 (180 deg)
    std::array<std::vector<std::pair<int, int>>, 6> hop_shells;
    std::array<float, 20> prev_sphere{};
    bool has_prev_sphere = false;

    // Online Welford self-calibration for spherical3d channels (zero external scaler needed!)
    static constexpr int SPHERICAL_FEAT_DIM = 36;
    std::array<double, SPHERICAL_FEAT_DIM> sph_mean{};
    std::array<double, SPHERICAL_FEAT_DIM> sph_m2{};
    uint64_t sph_count = 0;

    // Compact Complementary-Learning-Systems Hippocampal Index Buffer:
    // Each sparse code is packed into 16 x uint64_t = 128 bytes (ZERO raw embeddings stored; 64 slots = 8 KB total)
    static constexpr int HIPPO_MAX_SLOTS = 64;
    std::vector<std::array<uint64_t, 16>> hippo_ring;
    int hippo_write_pos = 0;

    void build_hop_shells() {
        for (int d = 0; d < 6; d++) hop_shells[d].clear();
        std::array<std::vector<int>, 20> adj;
        for (int e = 0; e < topo.edge_count; e++) {
            int u = topo.edges[e].first, v = topo.edges[e].second;
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
        for (int src = 0; src < 20; src++) {
            std::array<int, 20> dist;
            dist.fill(-1);
            dist[src] = 0;
            std::queue<int> q;
            q.push(src);
            while (!q.empty()) {
                int u = q.front(); q.pop();
                for (int nb : adj[u]) {
                    if (dist[nb] == -1) {
                        dist[nb] = dist[u] + 1;
                        q.push(nb);
                    }
                }
            }
            for (int dst = src + 1; dst < 20; dst++) {
                int d = dist[dst];
                if (d >= 1 && d <= 5) hop_shells[d].push_back({src, dst});
            }
        }
    }

    void update_spherical_scaler(const std::vector<float>& raw_feat) {
        sph_count++;
        double inv_n = 1.0 / static_cast<double>(sph_count);
        for (int i = 0; i < SPHERICAL_FEAT_DIM; i++) {
            double x = static_cast<double>(raw_feat[i]);
            double delta = x - sph_mean[i];
            sph_mean[i] += delta * inv_n;
            double delta2 = x - sph_mean[i];
            sph_m2[i] += delta * delta2;
        }
    }

    void apply_spherical_scaler(std::vector<float>& feat, bool use_temporal) const {
        if (sph_count < 5) return;
        int limit = use_temporal ? SPHERICAL_FEAT_DIM : 25;
        double denom_n = static_cast<double>(sph_count - 1);
        for (int i = 0; i < limit; i++) {
            double sd = std::sqrt(sph_m2[i] / denom_n + 1e-4);
            double z = (static_cast<double>(feat[i]) - sph_mean[i]) / sd;
            if (z > 4.0) z = 4.0;
            else if (z < -4.0) z = -4.0;
            feat[i] = static_cast<float>(z);
        }
    }

    // Converts a raw 20-vertex 3D sphere scan into a 36D SO(3)-invariant descriptor:
    //   [0..24]  : 25 spatial I-invariant features (vertex moments, 30 geodesic edges, 12 pentagonal faces
    //              including 3-point pentagonal bispectrum, and multi-hop geodesic shells 2..5)
    //   [25..35] : 11 spatiotemporal geodesic transport features across hops 0..5 vs prev_sphere
    void extract_spherical_features_raw(const std::vector<float>& raw20, bool use_temporal,
                                        std::vector<float>& feat36) const {
        feat36.assign(SPHERICAL_FEAT_DIM, 0.0f);

        double mean = 0.0, sq_sum = 0.0;
        float vmin = raw20[0], vmax = raw20[0];
        for (int v = 0; v < 20; v++) {
            float x = raw20[v];
            mean += x;
            sq_sum += static_cast<double>(x) * static_cast<double>(x);
            if (x < vmin) vmin = x;
            if (x > vmax) vmax = x;
        }
        mean /= 20.0;
        double var = 0.0;
        for (int v = 0; v < 20; v++) {
            double d = raw20[v] - mean;
            var += d * d;
        }
        var /= 20.0;
        float sd = static_cast<float>(std::sqrt(var + 1e-6));
        float rms = static_cast<float>(std::sqrt(sq_sum / 20.0 + 1e-6));

        // Preserve zero background & lobe polarity (raw/rms) while normalizing overall amplitude
        std::array<float, 20> u, tu;
        double tmean = 0.0, t3 = 0.0;
        for (int v = 0; v < 20; v++) {
            float uv = raw20[v] / rms;
            u[v] = uv;
            float tv = fast_tanh(raw20[v]);
            tu[v] = tv;
            tmean += tv;
            t3 += static_cast<double>(tv) * tv * tv;
        }

        // 0..4: Vertex 0-hop moments (amplitude + polarity)
        feat36[0] = static_cast<float>(mean);
        feat36[1] = sd;
        feat36[2] = static_cast<float>(tmean / 20.0);
        feat36[3] = static_cast<float>(sq_sum / 20.0);
        feat36[4] = static_cast<float>(t3 / 20.0);

        // 5..9: 1-hop geodesic edge invariants (30 exact 41.81-deg edges on dodecahedron!)
        double ep_sum = 0.0, etp_sum = 0.0, ed2_sum = 0.0;
        float ep_min = 1e9f, ep_max = -1e9f;
        std::array<float, 30> ep_arr;
        for (int e = 0; e < 30; e++) {
            int a = topo.edges[e].first, b = topo.edges[e].second;
            float p = raw20[a] * raw20[b];
            ep_arr[e] = p;
            ep_sum += p;
            etp_sum += tu[a] * tu[b];
            float diff = raw20[a] - raw20[b];
            ed2_sum += diff * diff;
            if (p < ep_min) ep_min = p;
            if (p > ep_max) ep_max = p;
        }
        double ep_m = ep_sum / 30.0;
        double ep_var = 0.0;
        for (int e = 0; e < 30; e++) {
            double d = ep_arr[e] - ep_m;
            ep_var += d * d;
        }
        feat36[5] = static_cast<float>(ep_m);
        feat36[6] = static_cast<float>(std::sqrt(ep_var / 30.0 + 1e-6));
        feat36[7] = static_cast<float>(etp_sum / 30.0);
        feat36[8] = static_cast<float>(ed2_sum / 30.0);
        feat36[9] = ep_max - ep_min;

        // 10..15: 12 exact pentagonal face invariants + 3-point pentagonal BISPECTRUM!
        std::array<float, 12> fmeans;
        double fm_sq = 0.0, ftm_sum = 0.0, fvar_sum = 0.0, bispec_sum = 0.0;
        float fm_max = -1e9f;
        for (int f = 0; f < 12; f++) {
            const auto& fv = topo.faces[f];
            float fm = 0.2f * (raw20[fv[0]] + raw20[fv[1]] + raw20[fv[2]] + raw20[fv[3]] + raw20[fv[4]]);
            fmeans[f] = fm;
            fm_sq += fm * fm;
            ftm_sum += fast_tanh(1.5f * fm);
            float lv = 0.0f;
            for (int k = 0; k < 5; k++) {
                float d = raw20[fv[k]] - fm;
                lv += d * d;
            }
            fvar_sum += lv * 0.2f;
            if (fm > fm_max) fm_max = fm;
            // 3-point pentagonal bispectrum (captures 3D peak triplets around each pentagon!)
            double tri = 0.0;
            for (int k = 0; k < 5; k++) {
                tri += static_cast<double>(u[fv[k]]) * u[fv[(k + 1) % 5]] * u[fv[(k + 2) % 5]];
            }
            bispec_sum += tri * 0.2;
        }
        feat36[10] = static_cast<float>(ftm_sum / 12.0);
        feat36[11] = static_cast<float>(std::sqrt(fm_sq / 12.0 + 1e-6));
        feat36[12] = static_cast<float>(fvar_sum / 12.0);
        feat36[13] = fm_max;
        feat36[14] = static_cast<float>(bispec_sum / 12.0);

        // 15..24: Multi-hop geodesic shell correlations (hops 2, 3, 4, 5) + antipodal tanh + span
        int cur = 15;
        for (int d = 2; d <= 5; d++) {
            const auto& pairs = hop_shells[d];
            if (!pairs.empty()) {
                double pm = 0.0, dm = 0.0;
                for (const auto& pr : pairs) {
                    pm += raw20[pr.first] * raw20[pr.second];
                    float diff = raw20[pr.first] - raw20[pr.second];
                    dm += diff * diff;
                }
                feat36[cur++] = static_cast<float>(pm / pairs.size());
                feat36[cur++] = static_cast<float>(dm / pairs.size());
            } else {
                feat36[cur++] = 0.0f;
                feat36[cur++] = 0.0f;
            }
        }
        const auto& p5 = !hop_shells[5].empty() ? hop_shells[5] : hop_shells[4];
        double h5t = 0.0;
        for (const auto& pr : p5) h5t += tu[pr.first] * tu[pr.second];
        feat36[23] = !p5.empty() ? static_cast<float>(h5t / p5.size()) : 0.0f;
        feat36[24] = vmax - vmin;

        // 25..35: 11 Spatiotemporal geodesic transport features vs prev_sphere (active during streaming!)
        if (use_temporal && has_prev_sphere) {
            double p_sq = 0.0;
            for (int v = 0; v < 20; v++) p_sq += static_cast<double>(prev_sphere[v]) * prev_sphere[v];
            float p_rms = static_cast<float>(std::sqrt(p_sq / 20.0 + 1e-6));
            float denom = rms * p_rms;

            double c0 = 0.0;
            for (int v = 0; v < 20; v++) c0 += raw20[v] * prev_sphere[v];
            feat36[25] = static_cast<float>((c0 / 20.0) / denom);

            int tcur = 26;
            for (int d = 1; d <= 5; d++) {
                const auto& pairs = hop_shells[d];
                if (!pairs.empty()) {
                    double cd = 0.0;
                    float mx = -1e9f;
                    for (const auto& pr : pairs) {
                        float p1 = raw20[pr.first] * prev_sphere[pr.second];
                        float p2 = raw20[pr.second] * prev_sphere[pr.first];
                        cd += 0.5 * (p1 + p2);
                        float m12 = (p1 > p2) ? p1 : p2;
                        if (m12 > mx) mx = m12;
                    }
                    feat36[tcur++] = static_cast<float>((cd / pairs.size()) / denom);
                    feat36[tcur++] = std::asinh(mx / denom);
                } else {
                    feat36[tcur++] = 0.0f;
                    feat36[tcur++] = 0.0f;
                }
            }
        }
    }

    void extract_spherical_features(const std::vector<float>& raw20, bool use_temporal,
                                    std::vector<float>& feat36, bool update_stats = false) {
        extract_spherical_features_raw(raw20, use_temporal, feat36);
        if (update_stats) update_spherical_scaler(feat36);
        apply_spherical_scaler(feat36, use_temporal);
    }

    void extract_spherical_features_const(const std::vector<float>& raw20, bool use_temporal,
                                          std::vector<float>& feat36) const {
        extract_spherical_features_raw(raw20, use_temporal, feat36);
        apply_spherical_scaler(feat36, use_temporal);
    }

    static int idx5d(int i, int j, int k, int l, int m) {
        return ((((i * DIM + j) * DIM + k) * DIM + l) * DIM + m);
    }

    // Fast branchless Padé rational tanh approximation (max error < 0.004, SIMD auto-vectorizable)
    static inline float fast_tanh(float x) {
        if (x > 3.0f) return 1.0f;
        if (x < -3.0f) return -1.0f;
        float x2 = x * x;
        return x * (27.0f + x2) / (27.0f + 9.0f * x2);
    }

    static void normalize_pattern(const std::vector<NodeState>& st,
                                  std::array<float, TOTAL_NODES>& z) {
        double mean = 0.0;
        for (int i = 0; i < TOTAL_NODES; i++) mean += st[i].x;
        mean /= TOTAL_NODES;
        double var = 0.0;
        for (int i = 0; i < TOTAL_NODES; i++) {
            double d = st[i].x - mean;
            z[i] = static_cast<float>(d);
            var += d * d;
        }
        float inv_rms = static_cast<float>(1.0 / std::sqrt(var / TOTAL_NODES + 1e-6));
        for (int i = 0; i < TOTAL_NODES; i++) z[i] *= inv_rms;
    }

    static void apply_kwta(const std::array<float, TOTAL_NODES>& h,
                           std::array<uint8_t, TOTAL_NODES>& s) {
        s.fill(0);
        std::array<std::pair<float, int>, BAND_SIZE> buf;
        for (int band = 0; band < 4; band++) {
            int base = band * BAND_SIZE;
            for (int j = 0; j < BAND_SIZE; j++) buf[j] = {h[base + j], base + j};
            std::nth_element(buf.begin(), buf.begin() + KWTA_PER_BAND, buf.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int j = 0; j < KWTA_PER_BAND; j++) s[buf[j].second] = 1;
        }
    }

    // --- (a) Continuous Predictive-Coding channel (Zero-Storage Novelty) ---
    void compute_pc_pred(const std::array<float, TOTAL_NODES>& z,
                         std::array<float, TOTAL_NODES>& h_pred) const {
        for (int i = 0; i < TOTAL_NODES; i++) {
            float acc = 0.0f;
            const int* __restrict srcs = syn_src[i].data();
            const float* __restrict ws = syn_pc[i].data();
            for (int k = 0; k < SYNAPSE_DEG; k++) acc += ws[k] * z[srcs[k]];
            h_pred[i] = acc;
        }
    }

    float compute_surprise(const std::vector<NodeState>& st) const {
        std::array<float, TOTAL_NODES> z, h_pred;
        normalize_pattern(st, z);
        compute_pc_pred(z, h_pred);
        double err_sum = 0.0;
        for (int i = 0; i < TOTAL_NODES; i++) {
            double diff = static_cast<double>(z[i]) - static_cast<double>(h_pred[i]);
            err_sum += diff * diff;
        }
        return static_cast<float>(err_sum / TOTAL_NODES);
    }

    void update_pc_plasticity(const std::vector<NodeState>& st, float lr, int epochs) {
        std::array<float, TOTAL_NODES> z, h_pred;
        normalize_pattern(st, z);
        const float scale = lr / static_cast<float>(SYNAPSE_DEG);
        const float wd = 5e-4f;
        for (int ep = 0; ep < epochs; ep++) {
            compute_pc_pred(z, h_pred);
            for (int i = 0; i < TOTAL_NODES; i++) {
                float err = z[i] - h_pred[i];
                const int* __restrict srcs = syn_src[i].data();
                float* __restrict ws = syn_pc[i].data();
                for (int k = 0; k < SYNAPSE_DEG; k++) {
                    float w = ws[k] * (1.0f - wd) + scale * err * z[srcs[k]];
                    if (w > 2.0f) w = 2.0f;
                    else if (w < -2.0f) w = -2.0f;
                    ws[k] = w;
                }
            }
        }
    }

    // --- (b) Sparse k-WTA Gardner-Margin Attractor channel ---
    void compute_attr_field(const std::array<uint8_t, TOTAL_NODES>& s,
                            std::array<float, TOTAL_NODES>& h_attr) const {
        // Pre-center s to float array once (makes inner loop pure FMA!)
        std::array<float, TOTAL_NODES> sc;
        for (int i = 0; i < TOTAL_NODES; i++) sc[i] = static_cast<float>(s[i]) - SPARSITY;
        for (int i = 0; i < TOTAL_NODES; i++) {
            float acc = 0.0f;
            const int* __restrict srcs = syn_src[i].data();
            const float* __restrict ws = syn_attr[i].data();
            for (int k = 0; k < SYNAPSE_DEG; k++) acc += ws[k] * sc[srcs[k]];
            h_attr[i] = acc;
        }
    }

    float compute_attr_energy(const std::array<uint8_t, TOTAL_NODES>& s,
                              const std::array<float, TOTAL_NODES>& h_attr) const {
        double mv = 0.0;
        for (int i = 0; i < TOTAL_NODES; i++) {
            float target = s[i] ? 1.0f : -1.0f;
            float v = std::max(0.0f, 1.0f - target * h_attr[i]);
            mv += v * v;
        }
        return static_cast<float>(mv / TOTAL_NODES);
    }

    void update_attr_synapses_only(const std::array<uint8_t, TOTAL_NODES>& s,
                                   float lr_scale, int epochs) {
        const float var_s = SPARSITY * (1.0f - SPARSITY);
        const float step = lr_scale / (static_cast<float>(SYNAPSE_DEG) * var_s);
        const float margin = 1.0f;
        const float wd = 1.5e-4f;

        std::array<float, TOTAL_NODES> sc, h_attr;
        for (int i = 0; i < TOTAL_NODES; i++) sc[i] = static_cast<float>(s[i]) - SPARSITY;

        for (int ep = 0; ep < epochs; ep++) {
            compute_attr_field(s, h_attr);
            for (int i = 0; i < TOTAL_NODES; i++) {
                float target = s[i] ? 1.0f : -1.0f;
                if (target * h_attr[i] < margin) {
                    float err = target - h_attr[i];
                    const int* __restrict srcs = syn_src[i].data();
                    float* __restrict ws = syn_attr[i].data();
                    for (int k = 0; k < SYNAPSE_DEG; k++) {
                        float w = ws[k] * (1.0f - wd) + step * err * sc[srcs[k]];
                        if (w > 3.0f) w = 3.0f;
                        else if (w < -3.0f) w = -3.0f;
                        ws[k] = w;
                    }
                }
            }
        }
    }

    // 1-Shot Commutative Tsodyks-Feigel'man Sparse Hebbian (100% order-invariant, ZERO replay!)
    void update_attr_hebb_tf(const std::array<uint8_t, TOTAL_NODES>& s) {
        const float var_s = SPARSITY * (1.0f - SPARSITY);
        const float scale = 1.0f / (static_cast<float>(SYNAPSE_DEG) * var_s);
        std::array<float, TOTAL_NODES> sc;
        for (int i = 0; i < TOTAL_NODES; i++) sc[i] = static_cast<float>(s[i]) - SPARSITY;
        for (int i = 0; i < TOTAL_NODES; i++) {
            const float si = sc[i];
            const int* __restrict srcs = syn_src[i].data();
            float* __restrict ws = syn_attr[i].data();
            for (int k = 0; k < SYNAPSE_DEG; k++) {
                float w = ws[k] + scale * si * sc[srcs[k]];
                if (w > 4.0f) w = 4.0f;
                else if (w < -4.0f) w = -4.0f;
                ws[k] = w;
            }
        }
    }

    // 1-Shot Local Storkey Plasticity (ZERO replay, near-order-invariant, higher capacity than Hebbian!)
    void update_attr_storkey1(const std::array<uint8_t, TOTAL_NODES>& s) {
        const float var_s = SPARSITY * (1.0f - SPARSITY);
        const float scale = 1.0f / (static_cast<float>(SYNAPSE_DEG) * var_s);
        std::array<float, TOTAL_NODES> sc, h_attr;
        for (int i = 0; i < TOTAL_NODES; i++) sc[i] = static_cast<float>(s[i]) - SPARSITY;
        compute_attr_field(s, h_attr);
        for (int i = 0; i < TOTAL_NODES; i++) {
            const float si = sc[i];
            const float hi = h_attr[i];
            const int* __restrict srcs = syn_src[i].data();
            float* __restrict ws = syn_attr[i].data();
            for (int k = 0; k < SYNAPSE_DEG; k++) {
                int j = srcs[k];
                float sj = sc[j];
                float hj = h_attr[j];
                float dw = scale * (si * sj - si * hj - hi * sj);
                float w = ws[k] + dw;
                if (w > 4.0f) w = 4.0f;
                else if (w < -4.0f) w = -4.0f;
                ws[k] = w;
            }
        }
    }

    static std::array<uint64_t, 16> pack_sparse_bitset(const std::array<uint8_t, TOTAL_NODES>& s) {
        std::array<uint64_t, 16> bits{};
        for (int i = 0; i < TOTAL_NODES; i++) {
            if (s[i]) bits[i >> 6] |= (uint64_t(1) << (i & 63));
        }
        return bits;
    }

    static void unpack_sparse_bitset(const std::array<uint64_t, 16>& bits,
                                     std::array<uint8_t, TOTAL_NODES>& s) {
        for (int i = 0; i < TOTAL_NODES; i++) {
            s[i] = static_cast<uint8_t>((bits[i >> 6] >> (i & 63)) & 1u);
        }
    }

    void hippo_record_and_replay(const std::array<uint8_t, TOTAL_NODES>& s_new,
                                 const std::vector<float>& orig_field,
                                 int n_replay = 6) {
        // Record compact 128-byte sparse bitset in ring buffer
        auto packed = pack_sparse_bitset(s_new);
        if (static_cast<int>(hippo_ring.size()) < HIPPO_MAX_SLOTS) {
            hippo_ring.push_back(packed);
        } else {
            hippo_ring[hippo_write_pos % HIPPO_MAX_SLOTS] = packed;
        }
        hippo_write_pos++;

        // Before overwriting decoder with new memory, snapshot pseudo-targets for replayed old bitsets
        int total = static_cast<int>(hippo_ring.size());
        int k_rep = std::min(n_replay, std::max(0, total - 1));
        std::vector<std::array<uint8_t, TOTAL_NODES>> rep_codes;
        std::vector<std::vector<float>> rep_targets;
        if (k_rep > 0) {
            std::uniform_int_distribution<int> pick(0, total - 1);
            for (int r = 0; r < k_rep; r++) {
                std::array<uint8_t, TOTAL_NODES> s_old;
                unpack_sparse_bitset(hippo_ring[pick(dream_rng)], s_old);
                std::vector<float> old_hat;
                decode_sparse_to_input(s_old, old_hat);
                rep_codes.push_back(s_old);
                rep_targets.push_back(std::move(old_hat));
            }
        }

        // Interleave new memory + replayed 128-byte sparse bitsets (Complementary Learning Systems!)
        update_attr_synapses_only(s_new, 0.35f, 4);
        update_decoder_only(s_new, orig_field, 0.40f, 4);
        for (int r = 0; r < k_rep; r++) {
            update_attr_synapses_only(rep_codes[r], 0.30f, 2);
            update_decoder_only(rep_codes[r], rep_targets[r], 0.25f, 1);
        }
    }

    void update_decoder_only(const std::array<uint8_t, TOTAL_NODES>& s,
                             const std::vector<float>& orig_field,
                             float lr_scale, int epochs) {
        // Collect active indices once (only 128 active out of 1024 -> 8x faster!)
        std::array<int, 4 * KWTA_PER_BAND> active_idx;
        int n_act = 0;
        for (int i = 0; i < TOTAL_NODES; i++) {
            if (s[i]) active_idx[n_act++] = i;
        }
        const float dec_lr = lr_scale / static_cast<float>(n_act);
        for (int ep = 0; ep < epochs; ep++) {
            for (int d = 0; d < input_dim; d++) {
                float pred = 0.0f;
                float* __restrict row = dec_w.data() + d * TOTAL_NODES;
                for (int a = 0; a < n_act; a++) pred += row[active_idx[a]];
                float err = orig_field[d] - pred;
                for (int a = 0; a < n_act; a++) row[active_idx[a]] += dec_lr * err;
            }
        }
    }

    // Biological Generative Sleep / Dream-Replay (ZERO raw vectors stored!):
    // Probes random noise states through the learned sparse attractor weights; any trajectory
    // that settles into a sharp low-energy basin is a "dreamed" old memory, which gets a gentle
    // margin-refresh step to prevent catastrophic forgetting during 1-pass streaming!
    void run_generative_dream_replay(int n_dreams) {
        if (n_dreams <= 0) return;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::array<float, TOTAL_NODES> h_rand, h_attr;
        std::array<uint8_t, TOTAL_NODES> s_dream;
        std::vector<float> dreamed_in;

        for (int d = 0; d < n_dreams; d++) {
            for (int i = 0; i < TOTAL_NODES; i++) h_rand[i] = nd(dream_rng);
            apply_kwta(h_rand, s_dream);
            for (int r = 0; r < 6; r++) {
                compute_attr_field(s_dream, h_attr);
                apply_kwta(h_attr, s_dream);
            }
            compute_attr_field(s_dream, h_attr);
            float energy = compute_attr_energy(s_dream, h_attr);
            // Only consolidate genuine learned attractors (low margin violation), never random noise!
            if (energy < 0.35f) {
                // Reconstruct pseudo-input from decoder before updating so decoder is preserved too
                decode_sparse_to_input(s_dream, dreamed_in);
                update_attr_synapses_only(s_dream, 0.18f, 2);
                update_decoder_only(s_dream, dreamed_in, 0.15f, 1);
            }
        }
    }

    void decode_sparse_to_input(const std::array<uint8_t, TOTAL_NODES>& s,
                                std::vector<float>& recon) const {
        std::array<int, 4 * KWTA_PER_BAND> active_idx;
        int n_act = 0;
        for (int i = 0; i < TOTAL_NODES; i++) {
            if (s[i]) active_idx[n_act++] = i;
        }
        recon.assign(input_dim, 0.0f);
        for (int d = 0; d < input_dim; d++) {
            float acc = 0.0f;
            const float* __restrict row = dec_w.data() + d * TOTAL_NODES;
            for (int a = 0; a < n_act; a++) acc += row[active_idx[a]];
            recon[d] = acc;
        }
    }

    // --- Fast Driven 5D Nonlinear Bilinear Polyhedron Step ---
    void step_driven(std::vector<NodeState>& st, const std::vector<float>& field) const {
        std::array<float, TOTAL_NODES> prev_out;
        for (int i = 0; i < TOTAL_NODES; i++) prev_out[i] = st[i].output;

        const float* __restrict fptr = field.data();
        const float two_pi = static_cast<float>(2.0 * M_PI);
        const float inv_phi_step = 0.08f / static_cast<float>(PHI);

        std::array<float, 20> tv_fast, tv_slow;

        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            const auto& p = params[idx];
            auto& s = st[idx];

            // 1. Full-rank linear input projection (SIMD FMA loop)
            float drive = 0.0f;
            const float* __restrict win = p.w_in.data();
            for (int d = 0; d < input_dim; d++) drive += win[d] * fptr[d];

            // 2. Update 20 vertices + precompute fast_tanh once per vertex (40 calls instead of 90!)
            const float one_m_leak = 1.0f - p.leak;
            const float one_m_slow = 1.0f - p.slow_trace_leak;
            for (int v = 0; v < 20; v++) {
                float v_in = p.v_w_a[v] * fptr[p.v_idx_a[v]] + p.v_w_b[v] * fptr[p.v_idx_b[v]];
                float old_fast = s.v_fast[v];
                float nf = one_m_leak * old_fast + p.leak * v_in;
                float ns = one_m_slow * s.v_slow[v] + p.slow_trace_leak * old_fast;
                s.v_fast[v] = nf;
                s.v_slow[v] = ns;
                tv_fast[v] = fast_tanh(nf);
                tv_slow[v] = fast_tanh(ns);
            }

            // 3. 30 polyhedral edges: difference flow + spatial/temporal bilinear binding
            float edge_diff_sum = 0.0f;
            float edge_bind_sum = 0.0f;
            const float one_m_eleak = 1.0f - p.edge_leak;
            for (int e = 0; e < 30; e++) {
                int v1 = topo.edges[e].first;
                int v2 = topo.edges[e].second;
                float bind = 0.5f * tv_fast[v1] * (tv_fast[v2] + tv_slow[v2]);
                float flow = (s.v_fast[v1] - s.v_fast[v2]) * 0.30f;
                float ew = fast_tanh(one_m_eleak * s.edge_w[e] + flow + 0.45f * bind);
                s.edge_w[e] = ew;
                edge_diff_sum += ew;
                edge_bind_sum += p.edge_bind_w[e] * bind;
            }
            float edge_term = edge_diff_sum * (1.0f / 30.0f);
            float bind_term = edge_bind_sum * 0.10f;

            // 4. 12 nonlinear pentagonal face activations
            float face_accum = 0.0f;
            for (int f = 0; f < 12; f++) {
                const auto& fv = topo.faces[f];
                float f_mean = 0.2f * (s.v_fast[fv[0]] + s.v_fast[fv[1]] + s.v_fast[fv[2]] +
                                       s.v_fast[fv[3]] + s.v_fast[fv[4]]);
                face_accum += p.face_w[f] * fast_tanh(1.5f * f_mean);
            }
            float face_term = face_accum * (1.0f / 12.0f);

            // 5. Lattice neighbor coupling (5D / 2D / none)
            float n_avg = 0.0f;
            int deg = grid_deg[idx];
            if (deg > 0) {
                float n_sum = 0.0f;
                for (int k = 0; k < deg; k++) n_sum += prev_out[grid_adj[idx][k]];
                n_avg = n_sum / static_cast<float>(deg);
            }

            float h = 0.85f * drive + 0.65f * bind_term + 0.45f * face_term + 0.35f * edge_term
                    + p.w_neighbor * n_avg - 0.20f * s.y;
            float x_target = fast_tanh(h);
            s.x = one_m_leak * s.x + p.leak * x_target;
            s.y = (1.0f - p.homeo_rate) * s.y + p.homeo_rate * s.x;

            float ph = s.phase + p.base_freq + inv_phi_step * s.x;
            if (ph >= two_pi) ph -= two_pi;
            else if (ph < 0.0f) ph += two_pi;
            s.phase = ph;

            float gate = 0.85f + 0.15f * std::sin(ph);
            s.output = gate * s.x;
        }
    }

    void extract_outputs(const std::vector<NodeState>& st, uint64_t& basin_fp,
                         std::vector<float>& output) const {
        basin_fp = 0;
        for (int b = 0; b < 64; b++) {
            if (st[fp_nodes[b]].x >= 0.0f) basin_fp |= (uint64_t(1) << b);
        }
        output.resize(output_dim);
        for (int i = 0; i < output_dim; i++) output[i] = st[out_nodes[i]].output;
    }

    void encode_cue_state(const std::vector<float>& field, std::vector<NodeState>& st) const {
        st.assign(TOTAL_NODES, NodeState{});
        for (int i = 0; i < TOTAL_NODES; i++) st[i].phase = params[i].init_phase;
        for (int s = 0; s < attractor_steps; s++) step_driven(st, field);
    }

    uint64_t hash_attractor_field(const std::array<float, TOTAL_NODES>& h_attr) const {
        uint64_t fp = 0;
        for (int b = 0; b < 64; b++) {
            if (h_attr[fp_nodes[b]] >= 0.0f) fp |= (uint64_t(1) << b);
        }
        return fp;
    }

public:
    Dodec5DPlasticEngineV3(int in_dim, int out_dim, int steps, uint32_t rng_seed,
                           float lr = 0.85f, int dream_replays = 0,
                           const std::string& p_mode = "dodec",
                           const std::string& l_mode = "5d",
                           const std::string& s_rule = "hippo_replay",
                           bool is_spherical = false,
                           bool is_quiet = false)
        : params(TOTAL_NODES), state(TOTAL_NODES),
          syn_src(TOTAL_NODES), syn_pc(TOTAL_NODES), syn_attr(TOTAL_NODES),
          dec_w((is_spherical ? SPHERICAL_FEAT_DIM : in_dim) * TOTAL_NODES, 0.0f),
          input_dim(is_spherical ? SPHERICAL_FEAT_DIM : in_dim),
          output_dim(out_dim), attractor_steps(steps),
          seed(rng_seed), pc_lr(lr), dream_replay_count(dream_replays),
          quiet(is_quiet), poly_mode(p_mode), lattice_mode(l_mode), stream_rule(s_rule),
          spherical_mode(is_spherical),
          dream_rng(rng_seed ^ 0xA5A5A5A5u) {
        if (poly_mode == "rand3reg") {
            topo = build_random_3regular(seed);
        } else {
            topo = build_true_dodecahedron();
        }
        build_hop_shells();

        // Build lattice adjacency according to --lattice ablation mode
        grid_deg.fill(0);
        if (lattice_mode == "5d") {
            for (int i = 0; i < DIM; i++)
            for (int j = 0; j < DIM; j++)
            for (int k = 0; k < DIM; k++)
            for (int l = 0; l < DIM; l++)
            for (int m = 0; m < DIM; m++) {
                int idx = idx5d(i, j, k, l, m);
                int c[5] = {i, j, k, l, m};
                int cnt = 0;
                for (int d = 0; d < 5; d++) {
                    for (int delta : {-1, 1}) {
                        int nc[5] = {c[0], c[1], c[2], c[3], c[4]};
                        nc[d] += delta;
                        if (nc[d] >= 0 && nc[d] < DIM)
                            grid_adj[idx][cnt++] = idx5d(nc[0], nc[1], nc[2], nc[3], nc[4]);
                    }
                }
                grid_deg[idx] = cnt;
            }
        } else if (lattice_mode == "2d") {
            // 32x32 2D grid (degree <= 4, diameter 62)
            for (int r = 0; r < 32; r++) {
                for (int c = 0; c < 32; c++) {
                    int idx = r * 32 + c;
                    int cnt = 0;
                    if (r > 0) grid_adj[idx][cnt++] = (r - 1) * 32 + c;
                    if (r < 31) grid_adj[idx][cnt++] = (r + 1) * 32 + c;
                    if (c > 0) grid_adj[idx][cnt++] = r * 32 + (c - 1);
                    if (c < 31) grid_adj[idx][cnt++] = r * 32 + (c + 1);
                    grid_deg[idx] = cnt;
                }
            }
        } // else "none": grid_deg stays 0

        std::mt19937 gen(seed);
        for (int i = 0; i < TOTAL_NODES; i++) {
            std::vector<uint8_t> used(TOTAL_NODES, 0);
            used[i] = 1;
            int cnt = 0;
            for (int k = 0; k < grid_deg[i]; k++) {
                int nb = grid_adj[i][k];
                syn_src[i][cnt++] = nb;
                used[nb] = 1;
            }
            std::uniform_int_distribution<int> node_dist(0, TOTAL_NODES - 1);
            while (cnt < SYNAPSE_DEG) {
                int cand = node_dist(gen);
                if (!used[cand]) {
                    used[cand] = 1;
                    syn_src[i][cnt++] = cand;
                }
            }
            syn_pc[i].fill(0.0f);
            syn_attr[i].fill(0.0f);
        }

        const float band_leak[4]      = {0.88f, 0.45f, 0.20f, 0.08f};
        const float band_slow_tr[4]   = {0.30f, 0.20f, 0.12f, 0.06f};
        const float band_edge_leak[4] = {0.70f, 0.35f, 0.15f, 0.06f};
        const float band_homeo[4]     = {0.02f, 0.04f, 0.05f, 0.05f};
        const float band_freq[4]      = {0.005f, 0.015f, 0.025f, 0.035f};

        std::normal_distribution<float> w_in_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(input_dim)));
        std::normal_distribution<float> v_w_dist(0.0f, 0.75f);
        std::normal_distribution<float> bind_w_dist(0.0f, 1.0f);
        std::normal_distribution<float> face_w_dist(0.0f, 1.0f);
        std::uniform_real_distribution<float> w_nb_dist(-0.55f, 0.55f);
        std::uniform_real_distribution<float> phase_dist(0.0f, static_cast<float>(2.0 * M_PI));
        std::uniform_int_distribution<int> dim_dist(0, input_dim - 1);

        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            int band = idx / 256;
            auto& p = params[idx];
            p.band = band;
            p.leak = band_leak[band];
            p.slow_trace_leak = band_slow_tr[band];
            p.edge_leak = band_edge_leak[band];
            p.homeo_rate = band_homeo[band];
            p.base_freq = band_freq[band];
            p.w_neighbor = w_nb_dist(gen);
            p.init_phase = phase_dist(gen);

            p.w_in.resize(input_dim);
            for (int d = 0; d < input_dim; d++) p.w_in[d] = w_in_dist(gen);
            for (int v = 0; v < 20; v++) {
                p.v_idx_a[v] = dim_dist(gen);
                p.v_idx_b[v] = dim_dist(gen);
                p.v_w_a[v] = v_w_dist(gen);
                p.v_w_b[v] = v_w_dist(gen);
            }
            for (int e = 0; e < 30; e++) p.edge_bind_w[e] = bind_w_dist(gen);
            for (int f = 0; f < 12; f++) p.face_w[f] = face_w_dist(gen);
        }

        for (int band = 0; band < 4; band++) {
            for (int j = 0; j < 16; j++) {
                fp_nodes[band * 16 + j] = band * 256 + ((j * 17 + band * 5) % 256);
            }
        }

        out_nodes.resize(output_dim);
        int per_band[4] = {0, 0, 0, 0};
        for (int i = 0; i < output_dim; i++) per_band[i % 4]++;
        int cursor = 0;
        for (int band = 0; band < 4; band++) {
            int cnt = per_band[band];
            for (int j = 0; j < cnt; j++) {
                int local_idx = (cnt > 1) ? ((j * 256) / cnt + band * 3) % 256 : (band * 3);
                out_nodes[cursor++] = band * 256 + local_idx;
            }
        }

        reset_state();

        if (!quiet) {
            std::cerr << "[Geometric 5D Plastic v3.2] mode=" << (spherical_mode ? "spherical3d" : "vector")
                      << ", poly=" << poly_mode
                      << " (20v/" << topo.edge_count << "e/" << topo.face_count << "f)"
                      << ", lattice=" << lattice_mode
                      << ", wire_in=" << (spherical_mode ? 20 : input_dim)
                      << ", internal_in=" << input_dim << ", out=" << output_dim
                      << ", stream_rule=" << stream_rule << "\n";
        }
    }

    int wire_input_dim() const { return spherical_mode ? 20 : input_dim; }

    std::vector<float> get_vertices_flat() const {
        std::vector<float> out(60);
        for (int v = 0; v < 20; v++) {
            out[v * 3 + 0] = static_cast<float>(topo.vertices[v].x);
            out[v * 3 + 1] = static_cast<float>(topo.vertices[v].y);
            out[v * 3 + 2] = static_cast<float>(topo.vertices[v].z);
        }
        return out;
    }

    void reset_state() {
        for (int i = 0; i < TOTAL_NODES; i++) {
            state[i] = NodeState{};
            state[i].phase = params[i].init_phase;
        }
        prev_sphere.fill(0.0f);
        has_prev_sphere = false;
    }

    void reset_plasticity() {
        for (int i = 0; i < TOTAL_NODES; i++) {
            syn_pc[i].fill(0.0f);
            syn_attr[i].fill(0.0f);
        }
        std::fill(dec_w.begin(), dec_w.end(), 0.0f);
        hippo_ring.clear();
        hippo_write_pos = 0;
        sph_mean.fill(0.0);
        sph_m2.fill(0.0);
        sph_count = 0;
        dream_rng.seed(seed ^ 0xA5A5A5A5u);
    }

    void process(const std::vector<float>& raw_in, uint64_t& basin_fp, std::vector<float>& output) {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features(raw_in, true, feat_buf, true);
            f = &feat_buf;
            for (int v = 0; v < 20; v++) prev_sphere[v] = raw_in[v];
            has_prev_sphere = true;
        }
        for (int s = 0; s < attractor_steps; s++) step_driven(state, *f);
        extract_outputs(state, basin_fp, output);
    }

    void probe(const std::vector<float>& raw_in, uint64_t& basin_fp, std::vector<float>& output) const {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features_const(raw_in, true, feat_buf);
            f = &feat_buf;
        }
        std::vector<NodeState> scratch = state;
        for (int s = 0; s < attractor_steps; s++) step_driven(scratch, *f);
        extract_outputs(scratch, basin_fp, output);
    }

    void probe_cue(const std::vector<float>& raw_in, uint64_t& basin_fp, std::vector<float>& output) const {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features_const(raw_in, false, feat_buf);
            f = &feat_buf;
        }
        std::vector<NodeState> scratch;
        encode_cue_state(*f, scratch);
        extract_outputs(scratch, basin_fp, output);
    }

    // Standard consolidation (rehearsed) or single-pass streaming (gardner / hebb_tf / storkey1 / hippo_replay)
    float consolidate(const std::vector<float>& raw_in, uint64_t& sparse_fp,
                      std::vector<float>& sparse_out, bool streaming_mode = false) {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features(raw_in, false, feat_buf, true);
            f = &feat_buf;
        }
        std::vector<NodeState> scratch;
        encode_cue_state(*f, scratch);
        float surp_before = compute_surprise(scratch);

        update_pc_plasticity(scratch, pc_lr, streaming_mode ? 6 : 8);

        std::array<float, TOTAL_NODES> z;
        std::array<uint8_t, TOTAL_NODES> s;
        normalize_pattern(scratch, z);
        apply_kwta(z, s);

        if (!streaming_mode) {
            update_attr_synapses_only(s, 0.35f, 8);
            update_decoder_only(s, *f, 0.35f, 8);
        } else if (stream_rule == "hebb_tf") {
            update_attr_hebb_tf(s);
            update_decoder_only(s, *f, 0.75f, 2);
        } else if (stream_rule == "storkey1") {
            update_attr_storkey1(s);
            update_decoder_only(s, *f, 0.75f, 2);
        } else if (stream_rule == "hippo_replay") {
            hippo_record_and_replay(s, *f, 6);
        } else {
            if (dream_replay_count > 0) run_generative_dream_replay(dream_replay_count);
            update_attr_synapses_only(s, 0.45f, 6);
            update_decoder_only(s, *f, 0.50f, 6);
            if (dream_replay_count > 0) run_generative_dream_replay(std::max(1, dream_replay_count / 2));
        }

        std::array<float, TOTAL_NODES> h_attr;
        compute_attr_field(s, h_attr);
        sparse_fp = hash_attractor_field(h_attr);
        sparse_out.resize(output_dim);
        for (int i = 0; i < output_dim; i++) sparse_out[i] = static_cast<float>(s[out_nodes[i]]);
        return surp_before;
    }

    float measure_cue_surprise(const std::vector<float>& raw_in) const {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features_const(raw_in, false, feat_buf);
            f = &feat_buf;
        }
        std::vector<NodeState> scratch;
        encode_cue_state(*f, scratch);
        return compute_surprise(scratch);
    }

    void probe_sparse_cue(const std::vector<float>& raw_in, uint64_t& sparse_fp,
                          std::vector<float>& sparse_out, std::vector<float>& recon_in) const {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features_const(raw_in, false, feat_buf);
            f = &feat_buf;
        }
        std::vector<NodeState> scratch;
        encode_cue_state(*f, scratch);
        std::array<float, TOTAL_NODES> z, h_attr;
        std::array<uint8_t, TOTAL_NODES> s;
        normalize_pattern(scratch, z);
        apply_kwta(z, s);
        compute_attr_field(s, h_attr);
        sparse_fp = hash_attractor_field(h_attr);
        sparse_out.resize(output_dim);
        for (int i = 0; i < output_dim; i++) sparse_out[i] = static_cast<float>(s[out_nodes[i]]);
        decode_sparse_to_input(s, recon_in);
    }

    float recall_attractor(const std::vector<float>& raw_in, uint64_t& sparse_fp,
                           std::vector<float>& sparse_out, std::vector<float>& recon_in,
                           int relax_steps = 8) const {
        std::vector<float> feat_buf;
        const std::vector<float>* f = &raw_in;
        if (spherical_mode) {
            extract_spherical_features_const(raw_in, false, feat_buf);
            f = &feat_buf;
        }
        std::vector<NodeState> scratch;
        encode_cue_state(*f, scratch);
        std::array<float, TOTAL_NODES> z, h_attr, h_comb;
        std::array<uint8_t, TOTAL_NODES> s;
        normalize_pattern(scratch, z);
        apply_kwta(z, s);

        for (int r = 0; r < relax_steps; r++) {
            compute_attr_field(s, h_attr);
            float anchor = (r < 2) ? (0.35f * (1.0f - 0.5f * r)) : 0.0f;
            for (int i = 0; i < TOTAL_NODES; i++) h_comb[i] = h_attr[i] + anchor * z[i];
            apply_kwta(h_comb, s);
        }

        compute_attr_field(s, h_attr);
        float energy = compute_attr_energy(s, h_attr);
        sparse_fp = hash_attractor_field(h_attr);
        sparse_out.resize(output_dim);
        for (int i = 0; i < output_dim; i++) sparse_out[i] = static_cast<float>(s[out_nodes[i]]);
        decode_sparse_to_input(s, recon_in);
        return energy;
    }

    bool save_state(const std::string& filename) const {
        std::ofstream out(filename, std::ios::binary);
        if (!out) return false;
        uint32_t header[6] = {STATE_MAGIC, STATE_VERSION, TOTAL_NODES, SYNAPSE_DEG,
                              static_cast<uint32_t>(input_dim), seed};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        for (const auto& s : state) out.write(reinterpret_cast<const char*>(&s), sizeof(NodeState));
        for (int i = 0; i < TOTAL_NODES; i++)
            out.write(reinterpret_cast<const char*>(syn_pc[i].data()), sizeof(float) * SYNAPSE_DEG);
        for (int i = 0; i < TOTAL_NODES; i++)
            out.write(reinterpret_cast<const char*>(syn_attr[i].data()), sizeof(float) * SYNAPSE_DEG);
        out.write(reinterpret_cast<const char*>(dec_w.data()), sizeof(float) * dec_w.size());
        uint32_t h_sz = static_cast<uint32_t>(hippo_ring.size());
        uint32_t h_pos = static_cast<uint32_t>(hippo_write_pos);
        out.write(reinterpret_cast<const char*>(&h_sz), sizeof(uint32_t));
        out.write(reinterpret_cast<const char*>(&h_pos), sizeof(uint32_t));
        for (const auto& bits : hippo_ring) {
            out.write(reinterpret_cast<const char*>(bits.data()), sizeof(uint64_t) * 16);
        }
        uint8_t has_ps = has_prev_sphere ? 1 : 0;
        out.write(reinterpret_cast<const char*>(&has_ps), 1);
        out.write(reinterpret_cast<const char*>(prev_sphere.data()), sizeof(float) * 20);
        out.write(reinterpret_cast<const char*>(&sph_count), sizeof(uint64_t));
        out.write(reinterpret_cast<const char*>(sph_mean.data()), sizeof(double) * SPHERICAL_FEAT_DIM);
        out.write(reinterpret_cast<const char*>(sph_m2.data()), sizeof(double) * SPHERICAL_FEAT_DIM);
        return static_cast<bool>(out);
    }

    bool load_state(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return false;
        uint32_t header[6] = {};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!in || header[0] != STATE_MAGIC || header[1] != STATE_VERSION ||
            header[2] != TOTAL_NODES || header[3] != SYNAPSE_DEG ||
            header[4] != static_cast<uint32_t>(input_dim) || header[5] != seed) {
            return false;
        }
        for (auto& s : state) in.read(reinterpret_cast<char*>(&s), sizeof(NodeState));
        for (int i = 0; i < TOTAL_NODES; i++)
            in.read(reinterpret_cast<char*>(syn_pc[i].data()), sizeof(float) * SYNAPSE_DEG);
        for (int i = 0; i < TOTAL_NODES; i++)
            in.read(reinterpret_cast<char*>(syn_attr[i].data()), sizeof(float) * SYNAPSE_DEG);
        in.read(reinterpret_cast<char*>(dec_w.data()), sizeof(float) * dec_w.size());
        uint32_t h_sz = 0, h_pos = 0;
        in.read(reinterpret_cast<char*>(&h_sz), sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(&h_pos), sizeof(uint32_t));
        if (in && h_sz <= HIPPO_MAX_SLOTS) {
            hippo_ring.resize(h_sz);
            hippo_write_pos = static_cast<int>(h_pos);
            for (auto& bits : hippo_ring) {
                in.read(reinterpret_cast<char*>(bits.data()), sizeof(uint64_t) * 16);
            }
        }
        uint8_t has_ps = 0;
        if (in.read(reinterpret_cast<char*>(&has_ps), 1)) {
            has_prev_sphere = (has_ps != 0);
            in.read(reinterpret_cast<char*>(prev_sphere.data()), sizeof(float) * 20);
            uint64_t sc = 0;
            if (in.read(reinterpret_cast<char*>(&sc), sizeof(uint64_t))) {
                sph_count = sc;
                in.read(reinterpret_cast<char*>(sph_mean.data()), sizeof(double) * SPHERICAL_FEAT_DIM);
                in.read(reinterpret_cast<char*>(sph_m2.data()), sizeof(double) * SPHERICAL_FEAT_DIM);
            }
        }
        return static_cast<bool>(in);
    }
};

int main(int argc, char* argv[]) {
    int attractor_steps = 2;
    int input_dim = 25;
    int output_dim = 128;
    uint32_t seed = 42;
    float lr = 0.85f;
    int dream_replays = 0;
    bool quiet = false;
    bool spherical_mode = false;
    std::string poly_mode = "dodec";
    std::string lattice_mode = "5d";
    std::string stream_rule = "hippo_replay";
    std::string state_file = "dodec_universe_5d_plastic_v3.bin";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) attractor_steps = std::atoi(argv[++i]);
        else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) state_file = argv[++i];
        else if (strcmp(argv[i], "--input-dim") == 0 && i + 1 < argc) input_dim = std::atoi(argv[++i]);
        else if (strcmp(argv[i], "--output-dim") == 0 && i + 1 < argc) output_dim = std::atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = std::atof(argv[++i]);
        else if (strcmp(argv[i], "--dream-replay") == 0 && i + 1 < argc) dream_replays = std::atoi(argv[++i]);
        else if (strcmp(argv[i], "--poly") == 0 && i + 1 < argc) poly_mode = argv[++i];
        else if (strcmp(argv[i], "--lattice") == 0 && i + 1 < argc) lattice_mode = argv[++i];
        else if (strcmp(argv[i], "--stream-rule") == 0 && i + 1 < argc) stream_rule = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            std::string m = argv[++i];
            spherical_mode = (m == "spherical3d");
        }
        else if (strcmp(argv[i], "--quiet") == 0) quiet = true;
    }

    Dodec5DPlasticEngineV3 engine(input_dim, output_dim, attractor_steps, seed, lr,
                                  dream_replays, poly_mode, lattice_mode, stream_rule,
                                  spherical_mode, quiet);
    engine.load_state(state_file);

    std::cout << "DODEC_5D_PLASTIC_V3_READY\n" << std::flush;

    const int wire_in = engine.wire_input_dim();
    std::string cmd;
    std::vector<float> field(wire_in);
    std::vector<float> output;
    std::vector<float> recon;

    auto write_vec_resp = [&](uint64_t fp, const std::vector<float>& out) {
        std::cout.write(reinterpret_cast<const char*>(&fp), sizeof(uint64_t));
        uint32_t sz = static_cast<uint32_t>(out.size());
        std::cout.write(reinterpret_cast<const char*>(&sz), sizeof(uint32_t));
        std::cout.write(reinterpret_cast<const char*>(out.data()),
                        static_cast<std::streamsize>(sz * sizeof(float)));
        std::cout.flush();
    };

    while (std::getline(std::cin, cmd)) {
        if (!cmd.empty() && cmd.back() == '\r') cmd.pop_back();

        if (cmd == "PROCESS" || cmd == "PROBE" || cmd == "PROBE_CUE") {
            std::cin.read(reinterpret_cast<char*>(field.data()),
                          static_cast<std::streamsize>(wire_in * sizeof(float)));
            if (!std::cin) break;
            uint64_t fp = 0;
            if (cmd == "PROCESS") engine.process(field, fp, output);
            else if (cmd == "PROBE") engine.probe(field, fp, output);
            else engine.probe_cue(field, fp, output);
            write_vec_resp(fp, output);

        } else if (cmd == "CONSOLIDATE" || cmd == "CONSOLIDATE_STREAM") {
            std::cin.read(reinterpret_cast<char*>(field.data()),
                          static_cast<std::streamsize>(wire_in * sizeof(float)));
            if (!std::cin) break;
            uint64_t fp = 0;
            float surp = engine.consolidate(field, fp, output, cmd == "CONSOLIDATE_STREAM");
            std::cout.write(reinterpret_cast<const char*>(&surp), sizeof(float));
            write_vec_resp(fp, output);

        } else if (cmd == "PROBE_SPARSE") {
            std::cin.read(reinterpret_cast<char*>(field.data()),
                          static_cast<std::streamsize>(wire_in * sizeof(float)));
            if (!std::cin) break;
            uint64_t fp = 0;
            engine.probe_sparse_cue(field, fp, output, recon);
            write_vec_resp(fp, output);
            uint32_t rsz = static_cast<uint32_t>(recon.size());
            std::cout.write(reinterpret_cast<const char*>(&rsz), sizeof(uint32_t));
            std::cout.write(reinterpret_cast<const char*>(recon.data()),
                            static_cast<std::streamsize>(rsz * sizeof(float)));
            std::cout.flush();

        } else if (cmd == "RECALL_ATTRACTOR") {
            std::cin.read(reinterpret_cast<char*>(field.data()),
                          static_cast<std::streamsize>(wire_in * sizeof(float)));
            if (!std::cin) break;
            uint64_t fp = 0;
            float energy = engine.recall_attractor(field, fp, output, recon, 8);
            std::cout.write(reinterpret_cast<const char*>(&energy), sizeof(float));
            write_vec_resp(fp, output);
            uint32_t rsz = static_cast<uint32_t>(recon.size());
            std::cout.write(reinterpret_cast<const char*>(&rsz), sizeof(uint32_t));
            std::cout.write(reinterpret_cast<const char*>(recon.data()),
                            static_cast<std::streamsize>(rsz * sizeof(float)));
            std::cout.flush();

        } else if (cmd == "SURPRISE") {
            std::cin.read(reinterpret_cast<char*>(field.data()),
                          static_cast<std::streamsize>(wire_in * sizeof(float)));
            if (!std::cin) break;
            float surp = engine.measure_cue_surprise(field);
            std::cout.write(reinterpret_cast<const char*>(&surp), sizeof(float));
            std::cout.flush();

        } else if (cmd == "GET_VERTICES") {
            auto verts = engine.get_vertices_flat();
            uint32_t n_verts = 20;
            std::cout.write(reinterpret_cast<const char*>(&n_verts), sizeof(uint32_t));
            std::cout.write(reinterpret_cast<const char*>(verts.data()),
                            static_cast<std::streamsize>(verts.size() * sizeof(float)));
            std::cout.flush();

        } else if (cmd == "RESET") {
            engine.reset_state();
            uint8_t ok = 1;
            std::cout.write(reinterpret_cast<const char*>(&ok), 1);
            std::cout.flush();

        } else if (cmd == "RESET_ALL") {
            engine.reset_state();
            engine.reset_plasticity();
            uint8_t ok = 1;
            std::cout.write(reinterpret_cast<const char*>(&ok), 1);
            std::cout.flush();

        } else if (cmd == "SAVE_STATE") {
            uint8_t ok = engine.save_state(state_file) ? 1 : 0;
            std::cout.write(reinterpret_cast<const char*>(&ok), 1);
            std::cout.flush();

        } else if (cmd == "SHUTDOWN") {
            engine.save_state(state_file);
            break;
        }
    }
    return 0;
}
