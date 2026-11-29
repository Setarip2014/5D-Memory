// Dodec_5d_geometric_server_v2.cpp - Rebuilt 5D Geometric-Oscillator Memory Engine
// TRUE regular dodecahedron per node: 20 vertices, 30 equal-length edges, 12 exact pentagonal faces
// 4x4x4x4x4 = 1024 nodes arranged in 4 coupled multi-timescale 4D sheets (fast -> slow)
// Wire-compatible with v1 (PROCESS, SAVE_STATE, SHUTDOWN) + PROBE, PROBE_CUE, RESET
//
// Compile: g++ -O3 -std=c++17 Dodec_5d_geometric_server_v2.cpp -o dodec_5d_server_v2

#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>
#include <random>
#include <cstring>
#include <fstream>
#include <chrono>
#include <numeric>
#include <cstdint>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double PHI = (1.0 + std::sqrt(5.0)) / 2.0;

// ==========================================================
//  3D VECTOR & TRUE REGULAR DODECAHEDRON GEOMETRY
// ==========================================================
struct Vec3 {
    double x, y, z;
    Vec3(double x_ = 0, double y_ = 0, double z_ = 0) : x(x_), y(y_), z(z_) {}
    double norm() const { return std::sqrt(x * x + y * y + z * z); }
    Vec3 normalized() const {
        double n = norm();
        return (n > 0.0) ? Vec3(x / n, y / n, z / n) : Vec3(0, 0, 0);
    }
    Vec3 operator+(const Vec3& o) const { return Vec3(x + o.x, y + o.y, z + o.z); }
    Vec3 operator-(const Vec3& o) const { return Vec3(x - o.x, y - o.y, z - o.z); }
    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
};

struct DodecTopology {
    std::array<Vec3, 20> vertices;
    std::array<std::pair<int, int>, 30> edges;
    std::array<std::array<int, 5>, 12> faces;
    int edge_count = 0;
    int face_count = 0;
};

DodecTopology build_true_dodecahedron() {
    DodecTopology topo;
    int idx = 0;

    // 8 cube vertices: (+-1, +-1, +-1)
    for (int sx : {-1, 1})
        for (int sy : {-1, 1})
            for (int sz : {-1, 1})
                topo.vertices[idx++] = Vec3(sx, sy, sz).normalized();

    double inv_phi = 1.0 / PHI;
    // 12 golden-ratio vertices: cyclic permutations of (0, +-PHI, +-1/PHI)
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            topo.vertices[idx++] = Vec3(0.0, s1 * PHI, s2 * inv_phi).normalized();
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            topo.vertices[idx++] = Vec3(s2 * inv_phi, 0.0, s1 * PHI).normalized();
    for (int s1 : {-1, 1})
        for (int s2 : {-1, 1})
            topo.vertices[idx++] = Vec3(s1 * PHI, s2 * inv_phi, 0.0).normalized();

    // True unit-sphere edge length of regular dodecahedron is 2 / (PHI * sqrt(3)) ~= 0.713644
    // Next nearest vertex distance is 2 / sqrt(3) ~= 1.154701
    constexpr double EDGE_THRESH = 0.85;
    std::array<std::vector<int>, 20> adj;
    topo.edge_count = 0;
    for (int i = 0; i < 20; i++) {
        for (int j = i + 1; j < 20; j++) {
            double d = (topo.vertices[i] - topo.vertices[j]).norm();
            if (d < EDGE_THRESH) {
                topo.edges[topo.edge_count++] = {i, j};
                adj[i].push_back(j);
                adj[j].push_back(i);
            }
        }
    }

    // Dual icosahedron vertices are the 12 exact face normals of the dodecahedron:
    // cyclic permutations of (0, +-1, +-PHI), normalized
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

    // For each face normal, the 5 vertices with largest dot product form that exact pentagon
    topo.face_count = 12;
    for (int f = 0; f < 12; f++) {
        std::array<std::pair<double, int>, 20> scored;
        for (int v = 0; v < 20; v++) {
            scored[v] = {topo.vertices[v].dot(face_normals[f]), v};
        }
        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < 5; k++) {
            topo.faces[f][k] = scored[k].second;
        }
    }

    return topo;
}

// ==========================================================
//  DYNAMIC STATE & NODE PARAMETERS
// ==========================================================
struct NodeState {
    std::array<double, 20> vertex_values{};
    std::array<double, 30> edge_weights{};
    double x = 0.0;
    double y = 0.0;
    double phase = 0.0;
    double output = 0.0;
};

struct NodeParams {
    // Heterogeneous input projection across all input_dim features
    std::vector<double> w_in;
    // Per-vertex input projection indices & signs (20 vertices -> distinct local receptive fields)
    std::array<int, 20> v_idx_a{};
    std::array<int, 20> v_idx_b{};
    std::array<double, 20> v_w_a{};
    std::array<double, 20> v_w_b{};
    // Per-face weights so nonlinear pentagonal faces contribute uniquely
    std::array<double, 12> face_w{};

    double w_neighbor = 0.0;    // Signed neighbor coupling
    double leak = 0.5;          // Timescale leak rate alpha in (0, 1]
    double edge_leak = 0.3;     // Edge fading memory rate
    double homeo_rate = 0.05;   // Symmetric homeostatic adaptation rate
    double base_freq = 0.02;    // Slow natural oscillator frequency
    double init_phase = 0.0;    // Deterministic initial phase for RESET
    int band = 0;               // 0=fast, 1=short, 2=medium, 3=slow
};

// ==========================================================
//  5D GEOMETRIC-OSCILLATOR ENGINE (v2)
// ==========================================================
class Dodec5DGeometricEngineV2 {
private:
    static constexpr int DIM = 4;
    static constexpr int TOTAL_NODES = 1024; // 4^5
    static constexpr uint32_t STATE_MAGIC = 0x444F4432; // "DOD2"
    static constexpr uint32_t STATE_VERSION = 2;

    DodecTopology topo;
    std::vector<NodeParams> params;
    std::vector<NodeState> state;

    // Precomputed 5D hypercube adjacency (zero heap allocs per query)
    std::array<std::array<int, 10>, TOTAL_NODES> adj_indices{};
    std::array<int, TOTAL_NODES> adj_counts{};

    // Precomputed strided indices for LSH fingerprint (64 nodes: 16 per timescale band)
    std::array<int, 64> fp_nodes{};
    // Precomputed strided indices for output readout (balanced across all 4 bands)
    std::vector<int> out_nodes;

    int input_dim;
    int output_dim;
    int attractor_steps;
    uint32_t seed;
    bool quiet;

    static int idx5d(int i, int j, int k, int l, int m) {
        return ((((i * DIM + j) * DIM + k) * DIM + l) * DIM + m);
    }

    void step_state(std::vector<NodeState>& st, const std::vector<double>& field) const {
        // Synchronous double-buffered neighbor outputs for clean symmetric 5D dynamics
        std::array<double, TOTAL_NODES> prev_out;
        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            prev_out[idx] = st[idx].output;
        }

        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            const auto& p = params[idx];
            auto& s = st[idx];

            // 1. Direct full-rank linear projection over all input dimensions
            double drive = 0.0;
            for (int d = 0; d < input_dim; d++) {
                drive += p.w_in[d] * field[d];
            }

            // 2. Update 20 dodecahedron vertices from heterogeneous local input pairs
            for (int v = 0; v < 20; v++) {
                double v_in = p.v_w_a[v] * field[p.v_idx_a[v]] + p.v_w_b[v] * field[p.v_idx_b[v]];
                s.vertex_values[v] = (1.0 - p.leak) * s.vertex_values[v] + p.leak * v_in;
            }

            // 3. Edge flow across 30 equal-length dodecahedral edges (fading-memory differences)
            double edge_accum = 0.0;
            for (int e = 0; e < 30; e++) {
                int v1 = topo.edges[e].first;
                int v2 = topo.edges[e].second;
                double flow = (s.vertex_values[v1] - s.vertex_values[v2]) * 0.35;
                s.edge_weights[e] = std::tanh((1.0 - p.edge_leak) * s.edge_weights[e] + flow);
                edge_accum += s.edge_weights[e];
            }
            double edge_mean = edge_accum / 30.0;

            // 4. Nonlinear pentagonal face activation (not algebraically redundant with vertex_sum)
            double face_accum = 0.0;
            for (int f = 0; f < 12; f++) {
                const auto& fv = topo.faces[f];
                double f_mean = 0.2 * (s.vertex_values[fv[0]] + s.vertex_values[fv[1]] +
                                       s.vertex_values[fv[2]] + s.vertex_values[fv[3]] +
                                       s.vertex_values[fv[4]]);
                // Nonlinear pentagon resonance (tanh squashing breaks linear redundancy)
                face_accum += p.face_w[f] * std::tanh(1.5 * f_mean);
            }
            double face_term = face_accum / 12.0;

            // 5. 5D hypercube neighbor coupling (using precomputed adjacency)
            double n_sum = 0.0;
            int deg = adj_counts[idx];
            for (int k = 0; k < deg; k++) {
                n_sum += prev_out[adj_indices[idx][k]];
            }
            double n_avg = (deg > 0) ? (n_sum / deg) : 0.0;

            // 6. Multi-timescale leaky oscillator activation
            double h = 0.95 * drive + 0.55 * face_term + 0.45 * edge_mean
                     + p.w_neighbor * n_avg - 0.25 * s.y;
            double x_target = std::tanh(h);
            s.x = (1.0 - p.leak) * s.x + p.leak * x_target;

            // 7. Symmetric homeostatic adaptation (opposes both + and - saturation)
            s.y = (1.0 - p.homeo_rate) * s.y + p.homeo_rate * s.x;

            // 8. Golden-ratio phase modulation (mild amplitude gate preserving sign)
            s.phase = std::fmod(s.phase + p.base_freq + 0.10 * s.x / PHI, 2.0 * M_PI);
            if (s.phase < 0.0) s.phase += 2.0 * M_PI;

            // Gate in [0.65, 1.0]: retains oscillatory modulation without zeroing out or collapsing rank
            double gate = 0.825 + 0.175 * std::sin(s.phase);
            s.output = gate * s.x;
        }
    }

    void extract_outputs(const std::vector<NodeState>& st, uint64_t& basin_fp,
                         std::vector<float>& output) const {
        // 64-bit multi-band locality-sensitive hash (SimHash sign bits):
        //   bits  0..15: Band 0 (fast cue)
        //   bits 16..31: Band 1 (short-term context)
        //   bits 32..47: Band 2 (medium-term episode)
        //   bits 48..63: Band 3 (slow theme)
        basin_fp = 0;
        for (int b = 0; b < 64; b++) {
            if (st[fp_nodes[b]].x >= 0.0) {
                basin_fp |= (uint64_t(1) << b);
            }
        }

        output.resize(output_dim);
        for (int i = 0; i < output_dim; i++) {
            output[i] = static_cast<float>(st[out_nodes[i]].output);
        }
    }

public:
    Dodec5DGeometricEngineV2(int in_dim, int out_dim, int steps, uint32_t rng_seed, bool is_quiet = false)
        : params(TOTAL_NODES), state(TOTAL_NODES),
          input_dim(in_dim), output_dim(out_dim), attractor_steps(steps), seed(rng_seed), quiet(is_quiet) {
        topo = build_true_dodecahedron();

        // Precompute 5D hypercube adjacency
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
                    if (nc[d] >= 0 && nc[d] < DIM) {
                        adj_indices[idx][cnt++] = idx5d(nc[0], nc[1], nc[2], nc[3], nc[4]);
                    }
                }
            }
            adj_counts[idx] = cnt;
        }

        // Four timescale bands along 5D axis i in {0, 1, 2, 3}
        const double band_leak[4]      = {0.88, 0.45, 0.20, 0.08};
        const double band_edge_leak[4] = {0.75, 0.35, 0.15, 0.06};
        const double band_homeo[4]     = {0.02, 0.04, 0.05, 0.05};
        const double band_freq[4]      = {0.005, 0.015, 0.025, 0.035};

        std::mt19937 gen(seed);
        std::normal_distribution<double> w_in_dist(0.0, 1.0 / std::sqrt(static_cast<double>(input_dim)));
        std::normal_distribution<double> v_w_dist(0.0, 0.7);
        std::normal_distribution<double> face_w_dist(0.0, 1.0);
        std::uniform_real_distribution<double> w_nb_dist(-0.65, 0.65);
        std::uniform_real_distribution<double> phase_dist(0.0, 2.0 * M_PI);
        std::uniform_int_distribution<int> dim_dist(0, input_dim - 1);

        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            int band = idx / 256; // axis i in {0, 1, 2, 3}
            auto& p = params[idx];
            p.band = band;
            p.leak = band_leak[band];
            p.edge_leak = band_edge_leak[band];
            p.homeo_rate = band_homeo[band];
            p.base_freq = band_freq[band];
            p.w_neighbor = w_nb_dist(gen);
            p.init_phase = phase_dist(gen);

            p.w_in.resize(input_dim);
            for (int d = 0; d < input_dim; d++) {
                p.w_in[d] = w_in_dist(gen);
            }
            for (int v = 0; v < 20; v++) {
                p.v_idx_a[v] = dim_dist(gen);
                p.v_idx_b[v] = dim_dist(gen);
                p.v_w_a[v] = v_w_dist(gen);
                p.v_w_b[v] = v_w_dist(gen);
            }
            for (int f = 0; f < 12; f++) {
                p.face_w[f] = face_w_dist(gen);
            }
        }

        // Precompute strided fingerprint nodes: 16 per band across the 256 nodes of each band
        for (int band = 0; band < 4; band++) {
            for (int j = 0; j < 16; j++) {
                fp_nodes[band * 16 + j] = band * 256 + ((j * 17 + band * 5) % 256);
            }
        }

        // Precompute output readout nodes balanced across all 4 bands (fast first, then short, med, slow)
        out_nodes.resize(output_dim);
        int per_band[4] = {0, 0, 0, 0};
        for (int i = 0; i < output_dim; i++) {
            per_band[i % 4]++;
        }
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
            std::cerr << "[Geometric 5D Dodec v2] Initialized 1024 nodes (4 timescale bands x 256)\n";
            std::cerr << "[Geometric 5D Dodec v2] Geometry: 20 vertices, " << topo.edge_count
                      << " edges, " << topo.face_count << " pentagonal faces\n";
            std::cerr << "[Geometric 5D Dodec v2] Dims: in=" << input_dim
                      << ", out=" << output_dim << ", steps=" << attractor_steps
                      << ", seed=" << seed << "\n";
        }
    }

    void reset_state() {
        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            auto& s = state[idx];
            s.vertex_values.fill(0.0);
            s.edge_weights.fill(0.0);
            s.x = 0.0;
            s.y = 0.0;
            s.phase = params[idx].init_phase;
            s.output = 0.0;
        }
    }

    // Stateful step: advances the persistent 5D universe
    void process(const std::vector<float>& field, uint64_t& basin_fp, std::vector<float>& output) {
        std::vector<double> field_d(field.begin(), field.end());
        for (int s = 0; s < attractor_steps; s++) {
            step_state(state, field_d);
        }
        extract_outputs(state, basin_fp, output);
    }

    // Non-mutating contextual probe: evaluates what the state WOULD become from current context
    void probe(const std::vector<float>& field, uint64_t& basin_fp, std::vector<float>& output) const {
        std::vector<NodeState> scratch = state;
        std::vector<double> field_d(field.begin(), field.end());
        for (int s = 0; s < attractor_steps; s++) {
            step_state(scratch, field_d);
        }
        extract_outputs(scratch, basin_fp, output);
    }

    // Non-mutating stateless cue probe: evaluates pure cue resonance from neutral state
    void probe_cue(const std::vector<float>& field, uint64_t& basin_fp, std::vector<float>& output) const {
        std::vector<NodeState> scratch(TOTAL_NODES);
        for (int idx = 0; idx < TOTAL_NODES; idx++) {
            scratch[idx].phase = params[idx].init_phase;
        }
        std::vector<double> field_d(field.begin(), field.end());
        for (int s = 0; s < attractor_steps; s++) {
            step_state(scratch, field_d);
        }
        extract_outputs(scratch, basin_fp, output);
    }

    bool save_state(const std::string& filename) const {
        std::ofstream out(filename, std::ios::binary);
        if (!out) return false;

        uint32_t header[5] = {STATE_MAGIC, STATE_VERSION, static_cast<uint32_t>(TOTAL_NODES),
                              static_cast<uint32_t>(input_dim), seed};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));

        for (const auto& s : state) {
            out.write(reinterpret_cast<const char*>(s.vertex_values.data()), sizeof(double) * 20);
            out.write(reinterpret_cast<const char*>(s.edge_weights.data()), sizeof(double) * 30);
            out.write(reinterpret_cast<const char*>(&s.x), sizeof(double));
            out.write(reinterpret_cast<const char*>(&s.y), sizeof(double));
            out.write(reinterpret_cast<const char*>(&s.phase), sizeof(double));
            out.write(reinterpret_cast<const char*>(&s.output), sizeof(double));
        }
        return static_cast<bool>(out);
    }

    bool load_state(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in) return false;

        uint32_t header[5] = {};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        if (!in || header[0] != STATE_MAGIC || header[1] != STATE_VERSION ||
            header[2] != static_cast<uint32_t>(TOTAL_NODES) ||
            header[3] != static_cast<uint32_t>(input_dim) ||
            header[4] != seed) {
            return false;
        }

        for (auto& s : state) {
            in.read(reinterpret_cast<char*>(s.vertex_values.data()), sizeof(double) * 20);
            in.read(reinterpret_cast<char*>(s.edge_weights.data()), sizeof(double) * 30);
            in.read(reinterpret_cast<char*>(&s.x), sizeof(double));
            in.read(reinterpret_cast<char*>(&s.y), sizeof(double));
            in.read(reinterpret_cast<char*>(&s.phase), sizeof(double));
            in.read(reinterpret_cast<char*>(&s.output), sizeof(double));
        }
        return static_cast<bool>(in);
    }
};

// ==========================================================
//  MAIN - HYPERCORTEX INTERFACE (v1 Wire-Compatible + v2 Ops)
// ==========================================================
int main(int argc, char* argv[]) {
    int attractor_steps = 2;
    int input_dim = 25;
    int output_dim = 25;
    uint32_t seed = 42;
    bool quiet = false;
    std::string state_file = "dodec_universe_5d_geometric_v2.bin";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            attractor_steps = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) {
            state_file = argv[++i];
        } else if (strcmp(argv[i], "--input-dim") == 0 && i + 1 < argc) {
            input_dim = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--output-dim") == 0 && i + 1 < argc) {
            output_dim = std::atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        }
    }

    Dodec5DGeometricEngineV2 engine(input_dim, output_dim, attractor_steps, seed, quiet);
    engine.load_state(state_file);

    std::cout << "DODEC_5D_GEOMETRIC_READY\n" << std::flush;

    std::string cmd;
    std::vector<float> field(input_dim);
    std::vector<float> output;

    while (std::getline(std::cin, cmd)) {
        if (!cmd.empty() && cmd.back() == '\r') cmd.pop_back();

        if (cmd == "PROCESS" || cmd == "PROBE" || cmd == "PROBE_CUE") {
            std::cin.read(reinterpret_cast<char*>(field.data()),
                          static_cast<std::streamsize>(input_dim * sizeof(float)));
            if (!std::cin) break;

            uint64_t basin_fp = 0;
            if (cmd == "PROCESS") {
                engine.process(field, basin_fp, output);
            } else if (cmd == "PROBE") {
                engine.probe(field, basin_fp, output);
            } else {
                engine.probe_cue(field, basin_fp, output);
            }

            std::cout.write(reinterpret_cast<const char*>(&basin_fp), sizeof(uint64_t));
            uint32_t size = static_cast<uint32_t>(output.size());
            std::cout.write(reinterpret_cast<const char*>(&size), sizeof(uint32_t));
            std::cout.write(reinterpret_cast<const char*>(output.data()),
                            static_cast<std::streamsize>(size * sizeof(float)));
            std::cout.flush();

        } else if (cmd == "RESET") {
            engine.reset_state();
            uint8_t ok = 1;
            std::cout.write(reinterpret_cast<const char*>(&ok), sizeof(uint8_t));
            std::cout.flush();

        } else if (cmd == "SAVE_STATE") {
            bool success = engine.save_state(state_file);
            uint8_t result = success ? 1 : 0;
            std::cout.write(reinterpret_cast<const char*>(&result), sizeof(uint8_t));
            std::cout.flush();

        } else if (cmd == "SHUTDOWN") {
            engine.save_state(state_file);
            break;
        }
    }

    return 0;
}
