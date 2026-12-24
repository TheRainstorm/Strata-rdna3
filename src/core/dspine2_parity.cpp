// src/core/dspine2_parity.cpp - standalone GPU numerical parity & microbenchmark for DSpine2-b8.
//
//     dspine2_parity <dspine2.pack> <parity_case.bin> [bench_rounds=0]
#include "strata/core/dspine2.hpp"
#include "strata/kernels/dspine2.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_bf16_host(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + r) >> 16);
}

uint16_t f32_to_f16_host(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t mant = u & 0x7FFFFFu;
    const int exp = (int) ((u >> 23) & 0xFFu) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t m = (mant | 0x800000u) >> (14 - exp);
        return (uint16_t) (sign | ((m + 1u) >> 1));
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    const uint32_t r = 0x1000u;
    const uint32_t h = ((uint32_t) exp << 10) + ((mant + r) >> 13);
    return (uint16_t) (sign | h);
}

void quant_row_q8_0(const float* src, int cols, uint8_t* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        const float* p = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(p[j]));
        const float d = amax / 127.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint16_t dh = f32_to_f16_host(d);
        uint8_t* o = dst + b * 34;
        o[0] = (uint8_t) (dh & 0xFFu);
        o[1] = (uint8_t) (dh >> 8);
        for (int j = 0; j < 32; ++j) {
            int q = (int) std::lrintf(p[j] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            o[2 + j] = (uint8_t) (int8_t) q;
        }
    }
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) m = std::fmax(m, std::fabs((double) a[i] - (double) b[i]));
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: dspine2_parity <dspine2.pack> <parity_case.bin> [bench_rounds=0]\n");
        return 2;
    }
    const std::string pack_path = argv[1];
    const std::string case_path = argv[2];
    const int bench_rounds = argc >= 4 ? std::atoi(argv[3]) : 0;

    std::FILE* f = std::fopen(case_path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", case_path.c_str()); return 1; }

    char magic[4];
    int32_t hdr[6];
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "DSPC", 4) != 0 ||
        std::fread(hdr, 4, 6, f) != 6 || hdr[0] != 1) {
        std::fprintf(stderr, "bad DSPC header\n");
        std::fclose(f);
        return 1;
    }
    const int32_t anc_tok = hdr[1], anc_pos = hdr[2], valid_prev = hdr[3];
    const int32_t n_cells_pool = hdr[4], k_cand = hdr[5];
    constexpr int H = 2048, V = 248320, B = 7, L = 5, PAGE = 64;

    auto rd = [&](auto& vec) {
        using T = typename std::remove_reference_t<decltype(vec)>::value_type;
        if (std::fread(vec.data(), sizeof(T), vec.size(), f) != vec.size()) {
            std::fprintf(stderr, "truncated parity case\n");
            std::exit(1);
        }
    };

    std::vector<float> h_prev(H), aux_prev(5 * H), bnd34(3 * H), bnd38(3 * H);
    std::vector<uint8_t> bnd_valid(3);
    std::vector<float> s34(128 * 32 * 128), s38(128 * 32 * 128);
    std::vector<uint16_t> qsa_k_f16((size_t) 5 * n_cells_pool * 2 * 256);
    std::vector<uint16_t> qsa_v_f16((size_t) 5 * n_cells_pool * 2 * 256);
    std::vector<int32_t> qsa_sel_slots(5 * 2048), qsa_sel_cnts(5);
    std::vector<float> base_emb(512 * H), base_lm(512 * H);
    std::vector<float> ref_h_entry(B * H), ref_h_layers(L * B * H), ref_h_raw(B * H), ref_tail_h(B * H);
    std::vector<int32_t> ref_p1_top16(B * 16), ref_out_toks(B);

    rd(h_prev); rd(aux_prev); rd(bnd34); rd(bnd38); rd(bnd_valid);
    rd(s34); rd(s38); rd(qsa_k_f16); rd(qsa_v_f16); rd(qsa_sel_slots); rd(qsa_sel_cnts);
    rd(base_emb); rd(base_lm);
    rd(ref_h_entry); rd(ref_h_layers); rd(ref_h_raw); rd(ref_p1_top16); rd(ref_tail_h); rd(ref_out_toks);
    std::fclose(f);

    std::printf("Expanding deterministic %dx%d BF16 embed & Q8_0 lm_head...\n", V, H);
    const size_t emb_rb = (size_t) H * 2;
    const size_t head_rb = (size_t) (H / 32) * 34;
    std::vector<uint16_t> host_emb((size_t) V * H);
    std::vector<uint8_t> host_head((size_t) V * head_rb);
    std::vector<float> tmp_row(H);
    for (int t = 0; t < V; ++t) {
        const uint64_t ut = (uint64_t) t;
        const int i1e = (int) (ut % 512), i2e = (int) ((ut * 17 + 31) % 512);
        const float sce = 0.5f + (float) (((ut * 2654435761ull) & 0xFFFFFFFFull) >> 24) / 255.0f;
        const float *be1 = base_emb.data() + (size_t) i1e * H, *be2 = base_emb.data() + (size_t) i2e * H;
        uint16_t* edst = host_emb.data() + (size_t) t * H;
        for (int d = 0; d < H; ++d) edst[d] = f32_to_bf16_host((be1[d] + 0.5f * be2[d]) * sce);

        const int i1l = (int) (ut % 512), i2l = (int) ((ut * 29 + 13) % 512);
        const float scl = 0.5f + (float) (((ut * 2246822519ull) & 0xFFFFFFFFull) >> 24) / 255.0f;
        const float *bl1 = base_lm.data() + (size_t) i1l * H, *bl2 = base_lm.data() + (size_t) i2l * H;
        for (int d = 0; d < H; ++d) {
            const uint16_t b = f32_to_bf16_host((bl1[d] + 0.5f * bl2[d]) * scl);
            uint32_t u = (uint32_t) b << 16;
            std::memcpy(&tmp_row[d], &u, 4);
        }
        quant_row_q8_0(tmp_row.data(), H, host_head.data() + (size_t) t * head_rb);
    }

    // Upload target buffers to GPU
    uint16_t* d_emb = nullptr;
    uint8_t* d_head = nullptr;
    float *d_s34 = nullptr, *d_s38 = nullptr;
    int32_t* d_pt = nullptr;
    const int n_pages = (n_cells_pool + PAGE - 1) / PAGE;
    std::vector<int32_t> h_pt(n_pages);
    for (int p = 0; p < n_pages; ++p) h_pt[p] = p;
    cudaMalloc(&d_emb, host_emb.size() * 2);
    cudaMalloc(&d_head, host_head.size());
    cudaMalloc(&d_s34, s34.size() * 4);
    cudaMalloc(&d_s38, s38.size() * 4);
    cudaMalloc(&d_pt, h_pt.size() * 4);
    cudaMemcpy(d_emb, host_emb.data(), host_emb.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_head, host_head.data(), host_head.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s34, s34.data(), s34.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_s38, s38.data(), s38.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice);

    // Repack QSA KV into Strata paged layout [page][kvh=2][page_size=64][hd=256]
    strata::kernels::QsaAttnPools pools[5]{};
    std::vector<uint16_t*> d_k_pools(5), d_v_pools(5);
    const size_t pool_elems = (size_t) n_pages * 2 * PAGE * 256;
    for (int li = 0; li < 5; ++li) {
        std::vector<uint16_t> kp(pool_elems, 0), vp(pool_elems, 0);
        for (int cell = 0; cell < n_cells_pool; ++cell) {
            const int pg = cell / PAGE, off = cell % PAGE;
            for (int kvh = 0; kvh < 2; ++kvh) {
                const size_t src = (((size_t) li * n_cells_pool + cell) * 2 + kvh) * 256;
                const size_t dst = (((size_t) pg * 2 + kvh) * PAGE + off) * 256;
                std::memcpy(kp.data() + dst, qsa_k_f16.data() + src, 256 * 2);
                std::memcpy(vp.data() + dst, qsa_v_f16.data() + src, 256 * 2);
            }
        }
        cudaMalloc(&d_k_pools[li], pool_elems * 2);
        cudaMalloc(&d_v_pools[li], pool_elems * 2);
        cudaMemcpy(d_k_pools[li], kp.data(), pool_elems * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_v_pools[li], vp.data(), pool_elems * 2, cudaMemcpyHostToDevice);
        pools[li].k_pool = d_k_pools[li];
        pools[li].v_pool = d_v_pools[li];
        pools[li].page_table = d_pt;
    }

    strata::core::Dspine2Drafter dsp;
    std::string err;
    if (!dsp.load(pack_path, 0, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    dsp.set_k_cand(k_cand);
    if (!dsp.bind_raw(30, d_emb, emb_rb, 8, d_head, head_rb, V, pools, PAGE, d_s34, d_s38, err)) {
        std::fprintf(stderr, "bind failed: %s\n", err.c_str());
        return 1;
    }

    std::vector<int32_t> got_toks(B), got_p1_top16(B * 16);
    std::vector<float> got_h_entry(B * H), got_h_layers(L * B * H), got_h_raw(B * H), got_tail_h(B * H);
    if (!dsp.run_parity(anc_tok, anc_pos, valid_prev, h_prev.data(), aux_prev.data(),
                        bnd34.data(), bnd38.data(), bnd_valid.data(),
                        qsa_sel_slots.data(), qsa_sel_cnts.data(),
                        got_toks.data(), got_h_entry.data(), got_h_layers.data(),
                        got_h_raw.data(), got_p1_top16.data(), got_tail_h.data(), err)) {
        std::fprintf(stderr, "run_parity failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("Stage 1 h_entry   : cos=%.6f max_diff=%.5f\n",
                cosine_sim(got_h_entry.data(), ref_h_entry.data(), B * H),
                max_abs_diff(got_h_entry.data(), ref_h_entry.data(), B * H));
    for (int li = 0; li < L; ++li) {
        std::printf("Stage 2 h_layer[%d]: cos=%.6f max_diff=%.5f\n", li,
                    cosine_sim(got_h_layers.data() + li * B * H, ref_h_layers.data() + li * B * H, B * H),
                    max_abs_diff(got_h_layers.data() + li * B * H, ref_h_layers.data() + li * B * H, B * H));
    }
    const double cos_hraw = cosine_sim(got_h_raw.data(), ref_h_raw.data(), B * H);
    std::printf("Stage 2 h_raw     : cos=%.6f max_diff=%.5f\n",
                cos_hraw, max_abs_diff(got_h_raw.data(), ref_h_raw.data(), B * H));

    int p1_top1_ok = 0;
    for (int s = 0; s < B; ++s) {
        if (got_p1_top16[s * 16] == ref_p1_top16[s * 16]) ++p1_top1_ok;
    }
    std::printf("Stage 3 p1 top-1  : %d/%d exact match\n", p1_top1_ok, B);

    const double cos_tail = cosine_sim(got_tail_h.data(), ref_tail_h.data(), B * H);
    const double cos_tail0 = cosine_sim(got_tail_h.data(), ref_tail_h.data(), H);
    std::printf("Stage 4 tail_h_fin: cos=%.6f (slot0=%.6f) max_diff=%.5f (slot0=%.5f)\n",
                cos_tail, cos_tail0,
                max_abs_diff(got_tail_h.data(), ref_tail_h.data(), B * H),
                max_abs_diff(got_tail_h.data(), ref_tail_h.data(), H));

    int tok_ok = 0;
    std::printf("Stage 4 out_toks  :\n");
    for (int s = 0; s < B; ++s) {
        const bool m = (got_toks[s] == ref_out_toks[s]);
        if (m) ++tok_ok;
        std::printf("  slot %d: got=%6d ref=%6d %s (p1 top1: got=%6d ref=%6d)\n",
                    s, got_toks[s], ref_out_toks[s], m ? "OK" : "DIFF",
                    got_p1_top16[s * 16], ref_p1_top16[s * 16]);
    }

    if (bench_rounds > 0) {
        // Warmup + graph capture
        int32_t tmp_out[B];
        for (int i = 0; i < 5; ++i) {
            if (!dsp.draft(anc_tok, anc_pos, tmp_out, nullptr, err)) {
                std::fprintf(stderr, "draft warmup failed: %s\n", err.c_str());
                return 1;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_rounds; ++i) {
            if (!dsp.draft(anc_tok, anc_pos, tmp_out, nullptr, err)) {
                std::fprintf(stderr, "draft bench failed: %s\n", err.c_str());
                return 1;
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Benchmark (%d rounds, graph capture %.1f ms): %.3f ms/round\n",
                    bench_rounds, dsp.ms_capture, ms / bench_rounds);
    }

    for (int li = 0; li < 5; ++li) { cudaFree(d_k_pools[li]); cudaFree(d_v_pools[li]); }
    cudaFree(d_pt); cudaFree(d_s38); cudaFree(d_s34); cudaFree(d_head); cudaFree(d_emb);

    const bool pass = (cos_hraw > 0.995 && cos_tail > 0.990 && tok_ok >= 6);
    std::printf("dspine2_parity: %s (%d/%d tokens exact)\n", pass ? "PASS" : "FAIL", tok_ok, B);
    return pass ? 0 : 1;
}
