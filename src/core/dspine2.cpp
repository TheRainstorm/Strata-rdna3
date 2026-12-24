// src/core/dspine2.cpp - see include/strata/core/dspine2.hpp.
#include "strata/core/dspine2.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dspine2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#if defined(STRATA_USE_HIP) && !defined(_WIN32)
#include "strata/core/own_dispatch.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

bool alloc_mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

}  // namespace

Dspine2Drafter::~Dspine2Drafter() {
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
    delete od_;
    od_ = nullptr;
#endif
    if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(blob_);
    fr(lm_core_q8_); fr(emb_core_bf16_); fr(p1_head_q4_);
    fr(h_prev_); fr(aux_prev_); fr(bnd34_); fr(bnd38_); fr(bnd_valid_);
    fr(qsa_sel_slots_); fr(qsa_sel_cnts_);
    fr(d_meta_);
    fr(xqp_); fr(xdp_); fr(xq_head_); fr(xil_head_);
    fr(raw_e_a_); fr(aux_cat_); fr(aux_lat_); fr(h_fused_); fr(mtp_cat_); fr(si_cat_); fr(anc_rms_);
    fr(mtp_delta_); fr(si_lat_); fr(tail_delta_); fr(taps6_flat_); fr(base_ctx_); fr(res_ctx5_);
    fr(ctx5_n_); fr(ctx_deltas_);
    fr(h_); fr(hn_); fr(hn_conv_); fr(hq_in_); fr(hkv_in_); fr(conv_dyn_);
    fr(q_raw_); fr(k_raw_); fr(v_raw_); fr(q_rot_); fr(k_blk_); fr(v_blk_);
    fr(qsa_opart_); fr(qsa_lsepart_); fr(ao_heads_); fr(qsa_stats_); fr(ao_); fr(o_adapt_lat_);
    fr(mlp_gate_); fr(mlp_up_); fr(mlp_out_);
    fr(gdn_q_d_); fr(gdn_z_d_); fr(gdn_kv_d_); fr(gdn_ab_d_); fr(gdn_q_bnd_); fr(gdn_kv_bnd_);
    fr(gdn_q_hv_); fr(gdn_k_hv_); fr(gdn_v_hv_); fr(gdn_g_); fr(gdn_beta_); fr(gdn_ogated_); fr(go_);
    fr(cg_h_down_); fr(cg_lat_); fr(cg_dyn_);
    fr(qsp_hq_n_); fr(qsp_read_gd_); fr(qsp_logits_core_); fr(qsp_c_logits_);
    fr(qsp_dyn_ids_); fr(qsp_dyn_nov_); fr(qsp_logits_dyn_); fr(qsp_p_core_); fr(qsp_p_dyn_);
    fr(qsp_act_cnt_); fr(qsp_act_idx_); fr(qsp_act_p_); fr(qsp_e_pred_);
    fr(qsp_e_in_7_); fr(qsp_en_7_); fr(qsp_hn_7_); fr(qsp_en_shared_); fr(qsp_e_lat_);
    fr(qsp_hn_shared_); fr(qsp_ctx_raw_); fr(qsp_u_spine_); fr(qsp_u_mod_);
    fr(qsp_steer_in_); fr(qsp_wproj_); fr(qsp_q_steer_);
    fr(p1_logits_); fr(topk_s1_v_); fr(topk_s1_i_); fr(p1_cand_ids_);
    fr(tail_cur_tok_); fr(tail_cat_); fr(tail_innov_cat_); fr(tail_innov_lat_); fr(tail_in_delta_);
    fr(tail_h_base_); fr(tail_gate_); fr(tail_up_); fr(tail_sw_delta_); fr(tail_m_); fr(tail_mn_);
    fr(tail_q_); fr(tail_k_); fr(tail_v_); fr(tail_k_buf_); fr(tail_v_buf_); fr(tail_ao_);
    fr(tail_pfx_delta_); fr(tail_cand_sc_);
    fr(dbg_h_entry_); fr(dbg_h_layers_); fr(dbg_tail_h_finals_);
    if (h_pairs_) cudaFreeHost(h_pairs_);
    if (ring_done_) cudaEventDestroy(ring_done_);
    if (p1_head_) cudaFree(p1_head_);
    if (dvocab_) cudaFree(dvocab_);
    if (h_p1_extra_) cudaFreeHost(h_p1_extra_);
    fr(d_p1_extra_);
    fr(d_ver_done_);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (ev_wait_) cudaEventDestroy(ev_wait_);
    if (ev_t0_) cudaEventDestroy(ev_t0_);
    if (ev_t1_) cudaEventDestroy(ev_t1_);
    if (profile_) {
        if (prof_rounds_ > 0) print_profile();
        for (int i = 0; i <= kProfBuckets; ++i)
            if (prof_ev_[i]) cudaEventDestroy(prof_ev_[i]);
    }
    if (cs_) cudaStreamDestroy(cs_);
}

void Dspine2Drafter::print_profile() const {
    if (!profile_ || prof_rounds_ <= 0) return;
    static const char* kNames[kProfBuckets] = {
        "1.entry", "2a.qsa_proj", "2a.qsa_attn", "2b.gdn_proj", "2b.gdn_state",
        "2c.mlp", "2d.qsp_core", "2d.qsp_dyn_dot", "2d.qsp_emb", "2d.qsp_spine",
        "3.p1_head", "3.p1_topk", "4.tail_gemm", "4.tail_dot"
    };
    double tot = 0.0;
    for (int i = 0; i < kProfBuckets; ++i) tot += prof_ms_[i];
    std::fprintf(stderr, "strata dspine2 profile (%lld rounds, sum=%.3f ms/round):\n",
                 (long long) prof_rounds_, tot / (double) prof_rounds_);
    for (int i = 0; i < kProfBuckets; ++i) {
        const double ms = prof_ms_[i] / (double) prof_rounds_;
        std::fprintf(stderr, "  %-16s %7.3f ms (%5.1f%%)\n", kNames[i], ms, tot > 0.0 ? 100.0 * prof_ms_[i] / tot : 0.0);
    }
}

void Dspine2Drafter::prof_mark(int idx, cudaStream_t cs) {
    if (profile_ && prof_ev_[idx]) cudaEventRecord(prof_ev_[idx], cs);
}

void Dspine2Drafter::prof_accum(int b, cudaEvent_t a, cudaEvent_t e) {
    if (!profile_ || !a || !e) return;
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, e);
    prof_ms_[b] += (double) ms;
}

const Dspine2Drafter::Tensor& Dspine2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dspine2: missing tensor " + name);
}

kernels::Df2Mat Dspine2Drafter::mat(const std::string& name, float* out) const {
    const Tensor& t = find(name);
    return kernels::Df2Mat{blob_ + t.off, out, (int) t.rows};
}

void Dspine2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs,
                          int ncols, cudaStream_t cs, const void* xq, const float* xd) const {
    kernels::Df2Mat q8m[3], q4m[3];
    int n8 = 0, n4 = 0, n_in = 0, rows8 = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        if (n_in == 0) n_in = (int) t.cols;
        kernels::Df2Mat m{blob_ + t.off, *o++, (int) t.rows};
        if (t.dtype == "q4_0") q4m[n4++] = m;
        else { q8m[n8++] = m; rows8 += (int) t.rows; }
    }
    if (n4 > 0) kernels::dsp2_gemm_q4(q4m, n4, xq, xd, n_in, ncols, cs);
    if (n8 > 0) {
#if __has_include("strata/core/geometry_selected.hpp")
        static const int wmma_min_cols = [] {
            const char* v = std::getenv("STRATA_DSP2_WMMA");
            if (!v || !v[0]) return 9;   // default: WMMA only for ncols > 8 (10-col merged GDN pass); NC<=8 uses faster gemm_rp_kernel
            return (v[0] == '0') ? 99 : std::atoi(v);
        }();
        static const int wmma_min_rows = [] {
            const char* v = std::getenv("STRATA_DSP2_WMMA_ROWS");
            return (v && v[0]) ? std::atoi(v) : 1536;
        }();
        if (ncols > 8 || (ncols >= wmma_min_cols && rows8 >= wmma_min_rows)) {
            if (kernels::df2_gemm_wide(q8m, n8, xq, xd, n_in, ncols, cs)) return;
        }
#endif
        kernels::df2_gemm(q8m, n8, xq, xd, n_in, ncols, cs);
    }
}

bool Dspine2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "dspine2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};

    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DSP2", 4) != 0 || hdr[1] != 1) {
        err = "dspine2: " + path + " is not a DSP2 v1 pack";
        return false;
    }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) {
        err = "dspine2: pack index truncated";
        return false;
    }
    const long data_off = 12 + (long) hdr[2];
    uint64_t total = 0;
    int hidden = 0, layers = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") hidden = std::atoi(c);
            else if (key == "layers") layers = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoi(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "pass1_topk") k_cand_ = std::atoi(c);
            else if (key == "k_sel") k_sel_ = std::atoi(c);
            else if (key == "w_loc") w_loc_ = std::atoi(c);
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    if (tensors_.empty() || hidden != kH || layers != kLayers) {
        err = "dspine2: unsupported pack shape (expected hidden=2048, layers=5)";
        return false;
    }
    if ((int64_t) hidden != kCompiledGeometry.n_embd) {
        err = "dspine2: pack hidden size 2048 does not match compiled geometry (" + std::string(kGeometryName) + ")";
        return false;
    }

    if (const char* kc = std::getenv("STRATA_DSP2_KCAND"); kc && kc[0]) {
        const int v = std::atoi(kc);
        if (v >= 16 && v <= 1944) k_cand_ = v;
    }
    if (const char* ug = std::getenv("STRATA_DSP2_GRAPH"); ug && ug[0] == '0') use_graph_ = false;
    if (const char* tm = std::getenv("STRATA_DSP2_TIMING"); tm && tm[0] == '1') timing_ = true;
    if (const char* pr = std::getenv("STRATA_DSP2_PROFILE"); pr && pr[0] == '1') {
        profile_ = true;
        use_graph_ = false;
        timing_ = true;
    }

    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) {
        err = "dspine2: pack weights do not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
        return false;
    }
    vram_ += total;

    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) {
        err = "dspine2: upload scratch alloc failed";
        return false;
    }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};

    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) {
            err = "dspine2: pack truncated on tensor " + t.name;
            return false;
        }
        if (t.name == "qsp.betas" && t.bytes == 16) std::memcpy(betas_, stage.data(), 16);
        if (t.name == "qsp.write_scales" && t.bytes == 16) std::memcpy(write_scales_, stage.data(), 16);
        if (t.name == "qsp.steer_scales" && t.bytes == 16) std::memcpy(steer_scales_, stage.data(), 16);

        if (t.dtype == "q8_0" || t.dtype == "q4_0") {
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspine2: weight upload failed";
                return false;
            }
            if (t.dtype == "q4_0") {
                kernels::dsp2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2,
                                      (int) t.cols, t.rows * t.cols / 32, nullptr);
            } else {
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols,
                                     (int) t.cols, t.rows * t.cols / 32, nullptr);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "dspine2: weight tiling failed on " + t.name;
                return false;
            }
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dspine2: weight upload failed";
            return false;
        }
    }

    int prio_lo = 0, prio_hi = 0;
    static const bool hi_prio = [] {
        const char* e = std::getenv("STRATA_DSP2_PRIO");
        if (e && e[0]) return e[0] != '0';
        const char* d = std::getenv("STRATA_DF2_PRIO");
        if (d && d[0]) return d[0] != '0';
        return true;   // default ON so DSpine2 gets its own hardware queue and overlaps ver.commit()
    }();
    if (const char* ov = std::getenv("STRATA_DSP2_OVERLAP"); ov && ov[0] == '0') overlap_ = false;
#if defined(STRATA_USE_HIP)
    if (hi_prio) (void) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    if (hi_prio) (void) cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dspine2: stream creation failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&ev_wait_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dspine2: event creation failed";
        return false;
    }
    if (timing_) {
        cudaEventCreate(&ev_t0_);
        cudaEventCreate(&ev_t1_);
    }
    if (profile_) {
        for (int i = 0; i <= kProfBuckets; ++i) cudaEventCreate(&prof_ev_[i]);
    }
    return alloc(err);
}

bool Dspine2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t q8_head_bytes = kernels::native_q8_1_bytes(kH, kProposals) + 4096;
    bool ok = true;
    ok = ok && dev(&h_prev_, kH) && dev(&aux_prev_, 5 * kH) && dev(&bnd34_, 3 * kH) && dev(&bnd38_, 3 * kH) &&
         dev(&bnd_valid_, 4) && dev(&qsa_sel_slots_, 5 * kKSel) && dev(&qsa_sel_cnts_, 5) && dev(&d_meta_, 16);
    ok = ok && dev((uint8_t**) &xqp_, (size_t) 8 * 12288 + 4096) && dev(&xdp_, (size_t) 8 * (12288 / 32) + 64) &&
         dev((uint8_t**) &xq_head_, q8_head_bytes) && dev((uint8_t**) &xil_head_, q8_head_bytes);
    // Entry
    ok = ok && dev(&raw_e_a_, kH) && dev(&aux_cat_, 5 * kH) && dev(&aux_lat_, 512) && dev(&h_fused_, kH) &&
         dev(&mtp_cat_, 2 * kH) && dev(&si_cat_, 2 * kH) && dev(&anc_rms_, 4) && dev(&mtp_delta_, kH) &&
         dev(&si_lat_, 3072) && dev(&tail_delta_, 6 * kH) && dev(&taps6_flat_, 6 * kH) && dev(&base_ctx_, kH) &&
         dev(&res_ctx5_, 5 * kH) && dev(&ctx5_n_, 5 * kH) && dev(&ctx_deltas_, 5 * kH);
    // Backbone
    ok = ok && dev(&h_, 7 * kH) && dev(&hn_, 7 * kH) && dev(&hn_conv_, 7 * kH) && dev(&hq_in_, 7 * kH) &&
         dev(&hkv_in_, 7 * kH) && dev(&conv_dyn_, 7 * 512) && dev(&q_raw_, 7 * 8192) && dev(&k_raw_, 7 * 512) &&
         dev(&v_raw_, 7 * 512) && dev(&q_rot_, 7 * 16 * 256) && dev(&k_blk_, 7 * 2 * 256) && dev(&v_blk_, 7 * 2 * 256) &&
         dev(&qsa_opart_, (size_t) 2 * kernels::kDsp2QsaSplitK * 56 * 256) &&
         dev(&qsa_lsepart_, (size_t) 2 * kernels::kDsp2QsaSplitK * 56) &&
         dev(&ao_heads_, 7 * 4096) && dev(&qsa_stats_, 7 * 32) && dev(&ao_, 7 * kH) && dev(&o_adapt_lat_, 7 * 256) &&
         dev(&mlp_gate_, 7 * 6144) && dev(&mlp_up_, 7 * 6144) && dev(&mlp_out_, 7 * kH);
    // CLSM GDN
    ok = ok && dev(&gdn_q_d_, 7 * 2048) && dev(&gdn_z_d_, 7 * 4096) && dev(&gdn_kv_d_, 7 * 6144) &&
         dev(&gdn_ab_d_, 7 * 64) && dev(&gdn_q_bnd_, 3 * 2048) && dev(&gdn_kv_bnd_, 3 * 6144) &&
         dev(&gdn_q_hv_, 32 * 7 * 128) && dev(&gdn_k_hv_, 32 * 7 * 128) && dev(&gdn_v_hv_, 32 * 7 * 128) &&
         dev(&gdn_g_, 32 * 7) && dev(&gdn_beta_, 32 * 7) && dev(&gdn_ogated_, 7 * 4096) && dev(&go_, 7 * kH) &&
         dev(&cg_h_down_, 7 * 128) && dev(&cg_lat_, 7 * 128) && dev(&cg_dyn_, 7 * kH);
    // QSP-Bridge
    ok = ok && dev(&qsp_hq_n_, 6 * kH) && dev(&qsp_read_gd_, 6 * 768) && dev(&qsp_logits_core_, 6 * 8192) &&
         dev(&qsp_c_logits_, 6 * 1024) && dev(&qsp_dyn_ids_, 6 * 512) && dev(&qsp_dyn_nov_, 6 * 512) &&
         dev(&qsp_logits_dyn_, 6 * 512) && dev(&qsp_p_core_, 6 * 8192) && dev(&qsp_p_dyn_, 6 * 512) &&
         dev(&qsp_act_cnt_, 6) && dev(&qsp_act_idx_, 6 * 8192) && dev(&qsp_act_p_, 6 * 8192) &&
         dev(&qsp_e_pred_, 6 * kH) && dev(&qsp_e_in_7_, 7 * kH) && dev(&qsp_en_7_, 7 * kH) &&
         dev(&qsp_hn_7_, 7 * kH) && dev(&qsp_en_shared_, 7 * 2048) && dev(&qsp_e_lat_, 7 * 512) &&
         dev(&qsp_hn_shared_, 7 * 1024) && dev(&qsp_ctx_raw_, 7 * 512) && dev(&qsp_u_spine_, 7 * 512) &&
         dev(&qsp_u_mod_, 7 * 512) && dev(&qsp_steer_in_, 7 * 1024) && dev(&qsp_wproj_, 7 * kH) &&
         dev(&qsp_q_steer_, 7 * kH);
    // Pass-1 + Tail
    ok = ok && dev(&p1_logits_, (size_t) 7 * vocab_) && dev(&topk_s1_v_, 7 * 2048) && dev(&topk_s1_i_, 7 * 2048) &&
         dev(&p1_cand_ids_, 7 * 2048) && dev(&tail_cur_tok_, 4) && dev(&tail_cat_, 6144) &&
         dev(&tail_innov_cat_, 2560) && dev(&tail_innov_lat_, 384) && dev(&tail_in_delta_, kH) &&
         dev(&tail_h_base_, kH) && dev(&tail_gate_, kH) && dev(&tail_up_, kH) && dev(&tail_sw_delta_, kH) &&
         dev(&tail_m_, kH) && dev(&tail_mn_, kH) && dev(&tail_q_, kH) && dev(&tail_k_, kH) && dev(&tail_v_, kH) &&
         dev(&tail_k_buf_, 16 * 7 * 128) && dev(&tail_v_buf_, 16 * 7 * 128) && dev(&tail_ao_, kH) &&
         dev(&tail_pfx_delta_, kH) && dev(&tail_cand_sc_, 2048);
    if (!ok) { err = "dspine2: workspace buffers do not fit in VRAM"; return false; }

    void *hd = nullptr, *dd = nullptr;
    if (!alloc_mapped(16 * 4, &hd, &dd)) { err = "dspine2: mapped meta alloc failed"; return false; }
    h_meta_ = (int32_t*) hd; m_meta_ = (int32_t*) dd;
    if (!alloc_mapped(16 * 4, &hd, &dd)) { err = "dspine2: mapped output alloc failed"; return false; }
    h_out_ = (int32_t*) hd; m_out_ = (int32_t*) dd;
    if (!alloc_mapped(64 * 4, &hd, &dd)) { err = "dspine2: mapped extra alloc failed"; return false; }
    h_p1_extra_ = (int32_t*) hd; m_p1_extra_ = (int32_t*) dd;
    if (!dev(&d_p1_extra_, 64) || !dev(&d_ver_done_, 1)) { err = "dspine2: sync/extra dev alloc failed"; return false; }
    cudaMemset(d_ver_done_, 0, sizeof(int32_t));
    static constexpr int32_t kCtrl[8] = {248044, 248045, 248046, 248068, 248069, 248070, 248071, 248072};
    for (int i = 0; i < 8; ++i) h_p1_extra_[i] = kCtrl[i];
    p1_extra_cnt_ = 8;
    p1_extra_next_ = 0;

    cudaMemset(xqp_, 0, (size_t) 8 * 12288 + 4096);
    cudaMemset(xdp_, 0, ((size_t) 8 * (12288 / 32) + 64) * sizeof(float));
    reset();
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dspine2Drafter::bind_raw(int emb_type, const void* emb_w, size_t emb_rb,
                              int head_type, const void* head_w, size_t head_rb, int vocab_size,
                              const kernels::QsaAttnPools qsa_pools[5], int qsa_page_size,
                              const float* gdn_state_34, const float* gdn_state_38, std::string& err) {
    const OnDevice on_device(device_);
    if (!emb_w || !head_w) { err = "dspine2: target embed and native head must be loaded"; return false; }
    emb_type_ = emb_type; emb_w_ = emb_w; emb_rb_ = emb_rb;
    head_type_ = head_type; head_w_ = head_w; head_rb_ = head_rb;
    vocab_ = vocab_size;
    for (int i = 0; i < 5; ++i) qsa_pools_[i] = qsa_pools[i];
    qsa_page_size_ = qsa_page_size;
    gdn_state_34_ = gdn_state_34;
    gdn_state_38_ = gdn_state_38;

    // Pre-extract QSP core_ids (8192 rows) for emb_core (BF16, 32 MiB) & lm_core (tiled Q4_0 9 MiB or Q8_0 17 MiB)
    constexpr int K_CORE = 8192;
    const char* lq4 = std::getenv("STRATA_DSP2_LMCORE_Q4");
    lm_core_is_q4_ = (lq4 == nullptr || lq4[0] != '0');
    const size_t lm_bytes = (size_t) K_CORE * (kH / 32) * (lm_core_is_q4_ ? 18 : 34);
    const size_t emb_bf16_bytes = (size_t) K_CORE * kH * sizeof(uint16_t);
    uint8_t* tmp_q8 = nullptr;
    if (lm_core_q8_) { cudaFree(lm_core_q8_); lm_core_q8_ = nullptr; }
    if (emb_core_bf16_) { cudaFree(emb_core_bf16_); emb_core_bf16_ = nullptr; }
    if (cudaMalloc((void**) &lm_core_q8_, lm_bytes) != cudaSuccess ||
        cudaMalloc((void**) &emb_core_bf16_, emb_bf16_bytes) != cudaSuccess ||
        (!lm_core_is_q4_ && cudaMalloc((void**) &tmp_q8, lm_bytes) != cudaSuccess)) {
        if (tmp_q8) cudaFree(tmp_q8);
        err = "dspine2: QSP core tables do not fit in VRAM";
        return false;
    }
    vram_ += lm_bytes + emb_bf16_bytes;

    const int32_t* d_core_ids = i32("qsp.core_ids");
    if (lm_core_is_q4_) {
        kernels::dsp2_gguf_extract_q4_0_tiled(head_type_, head_w_, head_rb_, d_core_ids, K_CORE, vocab_, kH, lm_core_q8_, cs_);
    } else {
        kernels::dsp2_gguf_extract_q8_0(head_type_, head_w_, head_rb_, d_core_ids, K_CORE, vocab_, kH, tmp_q8, cs_);
        kernels::df2_q8_tile(tmp_q8, lm_core_q8_, lm_core_q8_ + (size_t) K_CORE * kH, kH, (int64_t) K_CORE * kH / 32, cs_);
    }
    kernels::dsp2_gguf_extract_bf16(emb_type_, emb_w_, emb_rb_, d_core_ids, K_CORE, vocab_, kH, emb_core_bf16_, cs_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (tmp_q8) cudaFree(tmp_q8);
    if (se != cudaSuccess) {
        err = std::string("dspine2: QSP core extraction failed: ") + cudaGetErrorString(se);
        return false;
    }

    if (!setup_p1_vocab(err)) return false;
    if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
    bound_ = true;
    std::fprintf(stderr, "strata dspine2: bound (k_cand=%d, k_sel=%d, drafter %.0f MiB of VRAM)\n",
                 k_cand_, k_sel_, (double) vram_ / 1048576.0);
    return true;
}

bool Dspine2Drafter::bind(const NativeEmbed* embed, const NativeHead* head, const SessionState* ss,
                          const ModelGeometry* g, std::string& err) {
    if (!embed || !embed->device_data()) { err = "dspine2: requires native embedding (--native)"; return false; }
    if (!head || !head->loaded()) { err = "dspine2: requires native head (--native)"; return false; }
    if (!ss || !ss->qsa_states || !ss->gdn_state || !g) { err = "dspine2: missing session state"; return false; }
    if (g->n_layers != 40 || g->qsa_interval != 4) { err = "dspine2: expected 40-layer Qwen4 geometry"; return false; }

    kernels::QsaAttnPools pools[5];
    const int qsa_lids[5] = {23, 27, 31, 35, 39};
    for (int i = 0; i < 5; ++i) {
        const int qi = qsa_lids[i] / 4;  // 5, 6, 7, 8, 9
        const QsaState& st = ss->qsa_states[qi];
        if (st.kv_rot) {
            err = "dspine2: rotated KV (--kv-rot / q4_0) is not supported yet; use --kv int8 or fp16";
            return false;
        }
        pools[i] = qsa_attn_pools(st);
    }

    // Target GDN ordinals: layer l -> l - (l + 1) / 4 (L34 -> 26, L38 -> 29)
    const uint64_t gdn_floats = (uint64_t) g->ssm_state_size * g->ssm_v_heads * g->ssm_state_size +
                                (uint64_t) g->ssm_conv_channels * (g->ssm_d_conv - 1);
    const int gi34 = 34 - (35 / 4);  // 26
    const int gi38 = 38 - (39 / 4);  // 29
    const float* s34 = ss->gdn_state + (size_t) (gi34 - ss->gdn_ord0) * gdn_floats;
    const float* s38 = ss->gdn_state + (size_t) (gi38 - ss->gdn_ord0) * gdn_floats;

    return bind_raw(embed->type(), embed->device_data(), embed->row_bytes(),
                    head->type(), head->weights(), head->row_bytes(), head->rows(),
                    pools, (int) strata::kernels::qsa_real_shapes().page_size, s34, s38, err);
}

bool Dspine2Drafter::setup_p1_vocab(std::string& err) {
    if (const char* pf = std::getenv("STRATA_DSP2_P1_PREFIX"); pf != nullptr && pf[0] != '\0') {
        const int v = std::atoi(pf);
        if (v >= 32768 && v < vocab_) {
            p1_prefix_ = (v / 16) * 16;
            const char* pq4 = std::getenv("STRATA_DSP2_P1_Q4");
            if (pq4 != nullptr && pq4[0] == '1') {
                const size_t q4_bytes = (size_t) p1_prefix_ * (kH / 32) * 18;
                if (cudaMalloc((void**) &p1_head_q4_, q4_bytes) != cudaSuccess) {
                    err = "dspine2: Q4_0 Pass-1 prefix head does not fit in VRAM";
                    return false;
                }
                kernels::dsp2_gguf_extract_q4_0_tiled(head_type_, head_w_, head_rb_, nullptr, p1_prefix_, vocab_, kH, p1_head_q4_, cs_);
                if (cudaStreamSynchronize(cs_) != cudaSuccess) {
                    err = "dspine2: Q4_0 Pass-1 prefix head extract failed";
                    return false;
                }
                vram_ += q4_bytes;
                std::fprintf(stderr, "strata dspine2: Q4_0 tiled Pass-1 prefix head: %d/%d rows (%.1f MiB VRAM, 64-slot ctrl+extra ring)\n",
                             p1_prefix_, vocab_, (double) q4_bytes / 1048576.0);
            } else {
                std::fprintf(stderr, "strata dspine2: in-place Pass-1 prefix head: %d/%d rows (0 MiB extra VRAM, 64-slot ctrl+extra ring)\n",
                             p1_prefix_, vocab_);
            }
            return true;
        }
    }
    const char* vf = std::getenv("STRATA_DSP2_VOCAB");
    if (vf == nullptr || vf[0] == '\0' || p1_head_ != nullptr) return true;
    std::vector<int32_t> vocab;
    if (std::FILE* f = std::fopen(vf, "rb")) {
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (size >= 4 && size % 4 == 0) {
            vocab.resize((size_t) size / 4);
            if (std::fread(vocab.data(), 4, vocab.size(), f) != vocab.size()) vocab.clear();
        }
        std::fclose(f);
    }
    if (vocab.empty()) { std::fprintf(stderr, "strata dspine2: STRATA_DSP2_VOCAB %s unreadable: whole Pass-1 head\n", vf); return true; }
    constexpr int64_t kSpecialFrom = 248044;   // control / added tokens (the chat template's)
    const char* rv = std::getenv("STRATA_DSP2_RING");
    int64_t ring_cap = rv != nullptr && rv[0] ? std::max<int64_t>(0, std::atoll(rv)) : 2048;
    const int64_t rows = vocab_;
    std::vector<char> in((size_t) rows, 0);
    std::vector<int32_t> v2;
    v2.reserve(vocab.size() + 512 + (size_t) ring_cap);
    for (int32_t t : vocab) if (t >= 0 && t < rows && !in[(size_t) t]) { in[(size_t) t] = 1; v2.push_back(t); }
    for (int64_t t = kSpecialFrom; t < rows; ++t) if (!in[(size_t) t]) { in[(size_t) t] = 1; v2.push_back((int32_t) t); }
    p1_static_ = (int64_t) v2.size();
    ring_cap = std::min<int64_t>(ring_cap, rows - p1_static_);
    for (int64_t t = 0, k = 0; t < rows && k < ring_cap; ++t) if (!in[(size_t) t]) { in[(size_t) t] = 1; v2.push_back((int32_t) t); ++k; }
    n_p1_ = (int64_t) v2.size();
    ring_cap_ = ring_cap;
    if (cudaMalloc((void**) &dvocab_, (size_t) n_p1_ * 4) != cudaSuccess ||
        cudaMalloc((void**) &p1_head_, (size_t) n_p1_ * head_rb_) != cudaSuccess) {
        err = "dspine2: the pruned Pass-1 head does not fit";
        return false;
    }
    cudaMemcpy(dvocab_, v2.data(), (size_t) n_p1_ * 4, cudaMemcpyHostToDevice);
    kernels::gather_rows(static_cast<const uint8_t*>(head_w_), (int64_t) head_rb_, dvocab_, n_p1_, p1_head_, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dspine2: pruned Pass-1 head gather failed"; return false; }
    vram_ += (uint64_t) n_p1_ * (4 + head_rb_);
    slot_of_.assign((size_t) rows, -1);
    slot_tok_ = v2;
    for (size_t i = 0; i < v2.size(); ++i) slot_of_[(size_t) v2[i]] = (int32_t) i;
    if (ring_cap_ > 0) {
        void* hp = nullptr;
        if (cudaHostAlloc(&hp, (size_t) ring_cap_ * 2 * 4, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_pairs_, hp, 0) != cudaSuccess ||
            cudaEventCreateWithFlags(&ring_done_, cudaEventDisableTiming) != cudaSuccess) {
            err = "dspine2: the Pass-1 head ring's staging";
            return false;
        }
        h_pairs_ = (int32_t*) hp;
    }
    std::fprintf(stderr, "strata dspine2: pruned Pass-1 head: %lld static tokens + %lld ring slots (%.1f MiB, %s)\n",
                 (long long) p1_static_, (long long) ring_cap_, (double) ((uint64_t) n_p1_ * head_rb_) / 1048576.0, vf);
    return true;
}

void Dspine2Drafter::note_tokens(const int32_t* tok, int64_t n) {
    if (p1_prefix_ > 0 && h_p1_extra_ != nullptr) {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t t = tok[i];
            if (t < p1_prefix_ || t >= vocab_) continue;
            bool dup = false;
            for (int j = 0; j < p1_extra_cnt_; ++j) if (h_p1_extra_[j] == t) { dup = true; break; }
            if (dup) continue;
            if (p1_extra_cnt_ < 64) {
                h_p1_extra_[p1_extra_cnt_++] = t;
            } else {
                h_p1_extra_[8 + (p1_extra_next_++ % 56)] = t;
            }
        }
    }
    if (p1_head_ == nullptr || ring_cap_ <= 0) return;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t t = tok[i];
        if (t < 0 || (size_t) t >= slot_of_.size() || slot_of_[(size_t) t] >= 0) continue;
        const int64_t slot = p1_static_ + (ring_next_++ % ring_cap_);
        const int32_t old = slot_tok_[(size_t) slot];
        if (old >= 0) slot_of_[(size_t) old] = -1;
        slot_of_[(size_t) t] = (int32_t) slot;
        slot_tok_[(size_t) slot] = t;
        ring_pend_.push_back((int32_t) slot);
        ring_pend_.push_back(t);
    }
}

void Dspine2Drafter::note_tokens(const int64_t* tok, int64_t n) {
    if (p1_prefix_ <= 0 && (p1_head_ == nullptr || ring_cap_ <= 0)) return;
    std::vector<int32_t> t((size_t) std::max<int64_t>(n, 0));
    for (int64_t i = 0; i < n; ++i) t[(size_t) i] = (int32_t) tok[i];
    note_tokens(t.data(), n);
}

bool Dspine2Drafter::ring_flush(cudaStream_t s) {
    if (ring_pend_.empty()) return true;
    if (cudaEventSynchronize(ring_done_) != cudaSuccess) return false;   // the last scatter read its pairs
    std::vector<char> seen((size_t) ring_cap_, 0);
    int n = 0;
    for (size_t i = ring_pend_.size(); i >= 2; i -= 2) {   // each slot's latest token only
        const int32_t slot = ring_pend_[i - 2], t = ring_pend_[i - 1];
        const size_t k = (size_t) (slot - p1_static_);
        if (seen[k] || slot_tok_[(size_t) slot] != t) continue;
        seen[k] = 1;
        h_pairs_[2 * n] = slot; h_pairs_[2 * n + 1] = t; ++n;
    }
    ring_pend_.clear();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::df2_ring_scatter(head_w_, (int64_t) head_rb_, d_pairs_, n, p1_head_, dvocab_, s);
    ring_moved += n;
    // the draft graph may go out as own packets on another queue: the rows are in place before it starts
    return cudaEventRecord(ring_done_, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
}

void Dspine2Drafter::reset() {
    if (device_ < 0 || !h_prev_) return;
    const OnDevice on_device(device_);
    cudaMemsetAsync(h_prev_, 0, kH * sizeof(float), cs_);
    cudaMemsetAsync(aux_prev_, 0, 5 * kH * sizeof(float), cs_);
    cudaMemsetAsync(bnd34_, 0, 3 * kH * sizeof(float), cs_);
    cudaMemsetAsync(bnd38_, 0, 3 * kH * sizeof(float), cs_);
    cudaMemsetAsync(bnd_valid_, 0, 4, cs_);
    cudaMemsetAsync(qsa_sel_slots_, 0xFF, 5 * kKSel * sizeof(int32_t), cs_);
    cudaMemsetAsync(qsa_sel_cnts_, 0, 5 * sizeof(int32_t), cs_);
    p1_extra_cnt_ = 8;
    p1_extra_next_ = 0;
    pend_commit_.active = false;
    cudaStreamSynchronize(cs_);
}

bool Dspine2Drafter::commit_prefill(const float* head_mixed_opt, const float* tap_dev, int n_rows, int64_t new_seq_len,
                                    const int32_t* qsa_sel_5_opt, int64_t qsa_layer_stride, int64_t qsa_row_stride,
                                    int qsa_k_raw, bool is_cont, cudaStream_t wait_stream, std::string& err) {
    if (!h_prev_) { err = "dspine2: not loaded"; return false; }
    if (n_rows <= 0) return true;
    const OnDevice on_device(device_);
    cudaStream_t st = wait_stream ? wait_stream : cs_;
    try {
        kernels::dsp2_commit_states(head_mixed_opt, tap_dev, 7, 0, 5, 6, n_rows, new_seq_len, is_cont,
                                    h_prev_, aux_prev_, bnd34_, bnd38_, bnd_valid_, st);
        kernels::dsp2_normalize_qsa_slots(qsa_sel_5_opt, qsa_layer_stride, qsa_row_stride,
                                          n_rows - 1, qsa_k_raw, new_seq_len, k_sel_, w_loc_,
                                          qsa_sel_slots_, qsa_sel_cnts_, st);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        err = std::string("dspine2 commit_prefill sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void Dspine2Drafter::bind_verify_buffers(const float* head_mixed, const float* tap_dev,
                                         const int32_t* qsa_sel_5, int64_t qsa_layer_stride, int64_t qsa_row_stride) {
    ver_head_mixed_ = head_mixed;
    ver_tap_dev_ = tap_dev;
    ver_qsa_sel_5_ = qsa_sel_5;
    ver_qsa_lstride_ = qsa_layer_stride;
    ver_qsa_rstride_ = qsa_row_stride;
    if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
    if (bound_ && use_graph_) {
        std::string gerr;
        if (!ensure_graph(gerr)) {
            std::fprintf(stderr, "strata dspine2: eager graph capture warning: %s\n", gerr.c_str());
        }
    }
}

bool Dspine2Drafter::commit_verify(const float* head_mixed, const float* tap_dev, int n_commit, int64_t new_seq_len,
                                   const int32_t* qsa_sel_5, int64_t qsa_layer_stride, int64_t qsa_row_stride,
                                   int qsa_k_raw, cudaStream_t wait_stream, std::string& err, bool defer_to_draft) {
    if (!bound_) { err = "dspine2: not bound"; return false; }
    if (n_commit <= 0) return true;
    if (defer_to_draft && overlap_ && ver_tap_dev_ != nullptr &&
        ver_head_mixed_ == head_mixed && ver_tap_dev_ == tap_dev && ver_qsa_sel_5_ == qsa_sel_5 &&
        ver_qsa_lstride_ == qsa_layer_stride && ver_qsa_rstride_ == qsa_row_stride) {
        pend_commit_ = {true, n_commit, (int32_t) new_seq_len, qsa_k_raw};
        return true;
    }
    pend_commit_.active = false;
    const OnDevice on_device(device_);
    // Launch the two tiny state-commit kernels directly on wait_stream (ver.stream()) so they are
    // strictly ordered after ver.run()/ver.commit() and strictly before the next ver.run() without
    // any cross-stream race on ver's tap/head_mixed/qsa_sel buffers.
    cudaStream_t st = wait_stream ? wait_stream : cs_;
    try {
        kernels::dsp2_commit_states(head_mixed, tap_dev, 7, 0, 5, 6, n_commit, new_seq_len, /*is_cont=*/true,
                                    h_prev_, aux_prev_, bnd34_, bnd38_, bnd_valid_, st);
        kernels::dsp2_normalize_qsa_slots(qsa_sel_5, qsa_layer_stride, qsa_row_stride,
                                          n_commit - 1, qsa_k_raw, new_seq_len, k_sel_, w_loc_,
                                          qsa_sel_slots_, qsa_sel_cnts_, st);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dspine2Drafter::record_step(cudaStream_t cs, std::string& err, bool capture_dbg) {
    using namespace kernels;
    const bool prof = profile_ && !capture_dbg;
    auto pstart = [&]() { if (prof) cudaEventRecord(prof_ev_[0], cs); };
    auto pend = [&](int b) {
        if (!prof) return;
        cudaEventRecord(prof_ev_[1], cs);
        cudaEventSynchronize(prof_ev_[1]);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, prof_ev_[0], prof_ev_[1]);
        prof_ms_[b] += (double) ms;
        cudaEventRecord(prof_ev_[0], cs);
    };
    try {
        const int32_t* d_anc_tok = d_meta_ + 0;
        const int32_t* d_anc_pos = d_meta_ + 1;
        const int32_t* d_valid   = d_meta_ + 2;

        // ---- 0. Optional fused commit_verify (overlaps ver.commit() on wait_stream!) ----
        if (!capture_dbg && ver_tap_dev_ != nullptr) {
            dsp2_commit_verify_dev(ver_head_mixed_, ver_tap_dev_, 7, 0, 5, 6,
                                   ver_qsa_sel_5_, ver_qsa_lstride_, ver_qsa_rstride_,
                                   k_sel_, w_loc_, d_meta_ + 7,
                                   h_prev_, aux_prev_, bnd34_, bnd38_, bnd_valid_,
                                   qsa_sel_slots_, qsa_sel_cnts_, cs);
        }

        // ---- 1. Entry & 5-Layer Target Context Conditioning ----
        pstart();
        dsp2_gguf_gather_row(emb_type_, emb_w_, emb_rb_, d_anc_tok, vocab_, kH, raw_e_a_, cs);
        dsp2_aux5_rmsnorm(aux_prev_, d_valid, f32("aux.norms"), nullptr, eps_, cs, xqp_, xdp_);
        gemm({"aux.down"}, {aux_lat_}, 1, cs, xqp_, xdp_);
        dsp2_silu_quant(aux_lat_, 512, 1, xqp_, xdp_, cs);
        gemm({"aux.up"}, {h_fused_}, 1, cs, xqp_, xdp_);
        dsp2_add_f32(h_prev_, h_fused_, h_fused_, kH, cs);

        uint8_t* xq_si = static_cast<uint8_t*>(xqp_) + 2 * kH;
        float*   xd_si = xdp_ + (2 * kH) / 32;
        dsp2_entry_dual_eh_norm(raw_e_a_, h_fused_, d_valid,
                                f32("mtp.enorm"), f32("mtp.hnorm"),
                                f32("si.enorm"), f32("si.hnorm"),
                                nullptr, nullptr, anc_rms_, eps_, cs,
                                xqp_, xdp_, xq_si, xd_si);
        gemm({"mtp.eh"}, {mtp_delta_}, 1, cs, xqp_, xdp_);
        gemm({"si.down"}, {si_lat_}, 1, cs, xq_si, xd_si);
        dsp2_silu_quant(si_lat_, 512, 6, xqp_, xdp_, cs);
        {
            const void* w_ptrs[6];
            float* y_ptrs[6];
            for (int s = 0; s < 6; ++s) {
                w_ptrs[s] = blob_ + find("si.up." + std::to_string(s)).off;
                y_ptrs[s] = tail_delta_ + (size_t) s * kH;
            }
            dsp2_gemv_batched_q8(w_ptrs, y_ptrs, 6, xqp_, xdp_, 512, kH, cs);
        }

        dsp2_ctx_prepare(aux_prev_, h_prev_, d_valid, f32("ctx.fusion_probs"), nullptr, res_ctx5_, cs, xqp_, xdp_);
        gemm({"ctx.proj"}, {base_ctx_}, 1, cs, xqp_, xdp_);
        dsp2_ctx5_add_rmsnorm(base_ctx_, res_ctx5_, f32("ctx.norm"), nullptr, eps_, cs, xqp_, xdp_);
        {
            const void* w_ptrs[5];
            float* y_ptrs[5];
            const bool ctx_q4 = (find("ctx.inject.0").dtype == "q4_0");
            for (int li = 0; li < kLayers; ++li) {
                w_ptrs[li] = blob_ + find("ctx.inject." + std::to_string(li)).off;
                y_ptrs[li] = ctx_deltas_ + (size_t) li * kH;
            }
            if (ctx_q4) dsp2_gemv_batched_q4(w_ptrs, y_ptrs, kLayers, xqp_, xdp_, kH, kH, cs);
            else        dsp2_gemv_batched_q8(w_ptrs, y_ptrs, kLayers, xqp_, xdp_, kH, kH, cs);
        }

        // Fused quantize of hn_ into (xqp_, xdp_) ready for L0 aconv_proj!
        dsp2_slot_init_assemble(raw_e_a_, mtp_delta_, f32("mtp.gate"), tail_delta_, f32("si.slot_embed"),
                                anc_rms_, d_valid, ctx_deltas_, f32("ctx.gates"), f32("l.0.in_ln"),
                                h_, hn_, eps_, cs, xqp_, xdp_);
        pend(0);
        if (capture_dbg && dbg_h_entry_) {
            cudaMemcpyAsync(dbg_h_entry_, h_, 7 * kH * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        }

        // ---- 2. Five-Layer Backbone ----
        for (int li = 0; li < kLayers; ++li) {
            const std::string q = "l." + std::to_string(li) + ".";
            const bool has_steer = (li > 0);
            const float steer_sc = has_steer ? steer_scales_[li - 1] : 0.0f;

            // Attn conv prepare + optional steer (xqp_/xdp_ already holds quantized hn_ from slot_init or prev qsp_rms_writeback!)
            gemm({(q + "aconv_proj").c_str()}, {conv_dyn_}, 7, cs, xqp_, xdp_);
            if (!has_steer) {
                dsp2_conv2_prep_steer(hn_, conv_dyn_, f32(q + "aconv_base"),
                                      nullptr, 0.0f, hn_conv_, nullptr, nullptr, cs,
                                      xqp_, xdp_, nullptr, nullptr);
                gemm({(q + "q_proj").c_str(), (q + "k_proj").c_str(), (q + "v_proj").c_str()},
                     {q_raw_, k_raw_, v_raw_}, 7, cs, xqp_, xdp_);
            } else {
                uint8_t* xq_hq = static_cast<uint8_t*>(xqp_) + 20 * kH;
                float*   xd_hq = xdp_ + 20 * (kH / 32);
                uint8_t* xq_kv = static_cast<uint8_t*>(xqp_) + 30 * kH;
                float*   xd_kv = xdp_ + 30 * (kH / 32);
                dsp2_conv2_prep_steer(hn_, conv_dyn_, f32(q + "aconv_base"),
                                      qsp_q_steer_, steer_sc, hn_conv_, hq_in_, nullptr, cs,
                                      xq_hq, xd_hq, xq_kv, xd_kv);
                gemm({(q + "q_proj").c_str()}, {q_raw_}, 7, cs, xq_hq, xd_hq);
                gemm({(q + "k_proj").c_str(), (q + "v_proj").c_str()}, {k_raw_, v_raw_}, 7, cs, xq_kv, xd_kv);
            }

            dsp2_qsa_qkv_prep(q_raw_, k_raw_, v_raw_, d_anc_pos, theta_,
                              f32(q + "q_norm_1p"), f32(q + "q_scale_1p"), f32(q + "k_norm_1p"),
                              q_rot_, k_blk_, v_blk_, eps_, cs);
            pend(1);
            dsp2_qsa_splitk_attn(q_rot_, qsa_pools_[li], qsa_page_size_,
                                 qsa_sel_slots_ + (size_t) li * kKSel, qsa_sel_cnts_ + li,
                                 qsa_opart_, qsa_lsepart_, kDsp2QsaSplitK, cs);
            dsp2_qsa_combine_blk7_sink_gate(q_rot_, k_blk_, v_blk_, q_raw_, qsa_opart_, qsa_lsepart_,
                                            f32(q + "sink_logits"), nullptr, qsa_stats_, kDsp2QsaSplitK, cs,
                                            xqp_, xdp_);
            pend(2);

            gemm({(q + "o_proj").c_str()}, {ao_}, 7, cs, xqp_, xdp_);
            df2_quant_rows(ao_, kH, 7, xqp_, xdp_, cs);
            gemm({(q + "o_adapt_down").c_str()}, {o_adapt_lat_}, 7, cs, xqp_, xdp_);
            dsp2_bf16_gemm(bf16(q + "o_adapt_up"), o_adapt_lat_, ao_, 256, kH, 7, /*silu=*/1, /*add_to_y=*/true, cs);
            pend(1);

            // 2B. CLSM GDN Reader (layers 2, 3, 4)
            if (li >= 2) {
                const bool is_wy = (li >= 3);
                const float* bnd_src = (li <= 3) ? bnd34_ : bnd38_;
                const float* ssm_src = (li <= 3) ? gdn_state_34_ : gdn_state_38_;

                float* gdn_q_all  = p1_logits_;
                float* gdn_kv_all = p1_logits_ + 10 * 2048;
                uint8_t* xq_bq = static_cast<uint8_t*>(xqp_) + 17 * kH;
                float*   xd_bq = xdp_ + 17 * (kH / 32);
                uint8_t* xq_bk = static_cast<uint8_t*>(xqp_) + 27 * kH;
                float*   xd_bk = xdp_ + 27 * (kH / 32);
                uint8_t* xq_hn = static_cast<uint8_t*>(xqp_) + 30 * kH;
                float*   xd_hn = xdp_ + 30 * (kH / 32);

                dsp2_quant_rows_dup(bnd_src, kH, 3, xq_bq, xd_bq, is_wy ? xq_bk : nullptr, is_wy ? xd_bk : nullptr, cs);
                gemm({(q + "gdn_q_proj").c_str()}, {gdn_q_all}, 10, cs, xq_bq, xd_bq);
                if (!is_wy) {
                    gemm({(q + "gdn_z_proj").c_str(), (q + "cg_h_down").c_str()},
                         {gdn_z_d_, cg_h_down_}, 7, cs, xq_hn, xd_hn);
                } else {
                    gemm({(q + "gdn_kv_proj").c_str()}, {gdn_kv_all}, 10, cs, xq_bk, xd_bk);
                    gemm({(q + "gdn_z_proj").c_str(), (q + "gdn_ab_proj").c_str(), (q + "cg_h_down").c_str()},
                         {gdn_z_d_, gdn_ab_d_, cg_h_down_}, 7, cs, xq_hn, xd_hn);
                }
                pend(3);

                dsp2_gdn_conv4_prep(gdn_q_all + 3 * 2048, is_wy ? (gdn_kv_all + 3 * 6144) : nullptr, is_wy ? gdn_ab_d_ : nullptr,
                                    gdn_q_all, is_wy ? gdn_kv_all : nullptr, bnd_valid_,
                                    f32(q + "gdn_conv"), is_wy ? f32(q + "gdn_dt_bias") : nullptr,
                                    is_wy ? f32(q + "gdn_a_log") : nullptr,
                                    gdn_q_hv_, gdn_k_hv_, gdn_v_hv_, gdn_g_, gdn_beta_, is_wy, cs);
                if (!capture_dbg && li == 2 && d_ver_done_ != nullptr) {
                    // Ensure ver.commit() (running in parallel on ver.stream() for ~0.18 ms) has flushed gdn_state_34_/38_
                    // before Layer 2 reads it (~1.4 ms into the draft round, so normally already done!).
                    dsp2_wait_seq(d_ver_done_, d_meta_ + 6, cs);
                }
                dsp2_gdn_state_wy7_gated_norm(gdn_q_hv_, gdn_k_hv_, gdn_v_hv_, gdn_g_, gdn_beta_,
                                              gdn_z_d_, ssm_src, d_valid, f32(q + "gdn_norm"),
                                              nullptr, eps_, is_wy, cs, xqp_, xdp_);
                pend(4);
                gemm({(q + "gdn_out_proj").c_str()}, {go_}, 7, cs, xqp_, xdp_);

                dsp2_clsm_gate_lat(cg_h_down_, qsa_stats_, f32(q + "cg_s_down_w"), f32(q + "cg_s_down_b"), cg_lat_, cs);
                dsp2_bf16_gemm(bf16(q + "cg_gate_up"), cg_lat_, cg_dyn_, 128, kH, 7, /*none=*/0, /*add=*/false, cs);
                dsp2_clsm_gate_apply_add(ao_, go_, cg_dyn_, f32(q + "cg_base_scale"), cs);
                pend(3);
            }

            // 2C. Attn finish conv + residual + post_ln (fused quant!) -> MLP conv + SwiGLU + finish conv
            dsp2_conv2_finish_add_rmsnorm(ao_, conv_dyn_, f32(q + "aconv_base"), h_,
                                          f32(q + "post_ln"), h_, hn_, eps_, cs, xqp_, xdp_);
            gemm({(q + "mconv_proj").c_str()}, {conv_dyn_}, 7, cs, xqp_, xdp_);
            dsp2_conv2_prep_steer(hn_, conv_dyn_, f32(q + "mconv_base"), nullptr, 0.0f,
                                  nullptr, nullptr, nullptr, cs, xqp_, xdp_, nullptr, nullptr);
            gemm({(q + "mlp_gate").c_str(), (q + "mlp_up").c_str()}, {mlp_gate_, mlp_up_}, 7, cs, xqp_, xdp_);
            df2_swiglu_quant(mlp_gate_, mlp_up_, 7, 6144, xqp_, xdp_, cs);
            gemm({(q + "mlp_down").c_str()}, {mlp_out_}, 7, cs, xqp_, xdp_);

            const bool is_last = (li == kLayers - 1);
            dsp2_conv2_finish_add_rmsnorm(mlp_out_, conv_dyn_, f32(q + "mconv_base"), h_,
                                          is_last ? f32("norm.weight") : nullptr,
                                          h_, is_last ? hn_ : nullptr, eps_, cs,
                                          (is_last && p1_head_q4_ != nullptr) ? xqp_ : nullptr,
                                          (is_last && p1_head_q4_ != nullptr) ? xdp_ : nullptr);
            pend(5);

            // 2D. Inter-layer QSP-Bridge Hop (li = 0..3)
            if (!is_last) {
                const std::string qh = "qsp." + std::to_string(li) + ".";
                // Sender rows 0..5 (6 rows)
                df2_rms_quant(h_, f32(qh + "read_norm"), qsp_hq_n_, 6, kH, eps_, xqp_, xdp_, cs);
                gemm({(qh + "read_gd").c_str()}, {qsp_read_gd_}, 6, cs, xqp_, xdp_);
                // h_q = qsp_hq_n_ + swiglu(read_gd) @ read_up_scaled.T (in-place onto qsp_hq_n_)
                dsp2_bf16_gemm(bf16(qh + "read_up"), qsp_read_gd_, qsp_hq_n_, 384, kH, 6, /*swiglu=*/2, /*add=*/true, cs);

                df2_quant_rows(qsp_hq_n_, kH, 6, xqp_, xdp_, cs);
                if (lm_core_is_q4_) {
                    Df2Mat m_core{lm_core_q8_, qsp_logits_core_, 8192};
                    dsp2_gemm_q4(&m_core, 1, xqp_, xdp_, kH, 6, cs);
                    gemm({(qh + "router").c_str()}, {qsp_c_logits_}, 6, cs, xqp_, xdp_);
                } else {
                    Df2Mat qsp_mats[2] = {
                        Df2Mat{lm_core_q8_, qsp_logits_core_, 8192},
                        mat(qh + "router", qsp_c_logits_),
                    };
                    df2_gemm(qsp_mats, 2, xqp_, xdp_, kH, 6, cs);
                }

                dsp2_qsp_top2_clusters(qsp_c_logits_, i32("qsp.cluster_token_ids"), u8("qsp.cluster_is_novel"),
                                       qsp_dyn_ids_, qsp_dyn_nov_, cs);
                pend(6);
                dsp2_head_gather_dot(head_type_, head_w_, head_rb_, qsp_hq_n_, nullptr,
                                     qsp_dyn_ids_, qsp_dyn_nov_, -1.0e9f, qsp_logits_dyn_,
                                     6, 512, vocab_, kH, nullptr, nullptr, cs);
                pend(7);
                dsp2_qsp_softmax(qsp_logits_core_, qsp_logits_dyn_, betas_[li], qsp_p_core_, qsp_p_dyn_, cs);
                dsp2_qsp_core_emb(qsp_p_core_, emb_core_bf16_, qsp_act_cnt_, qsp_act_idx_, qsp_act_p_, qsp_e_pred_, cs);
                dsp2_qsp_dyn_emb_acc(emb_type_, emb_w_, emb_rb_, qsp_p_dyn_, qsp_dyn_ids_, qsp_e_pred_, vocab_, kH, cs);
                pend(8);
                dsp2_qsp_assemble_rms_quant(raw_e_a_, qsp_e_pred_, f32(qh + "emb_norm"),
                                            (li == kLayers - 2) ? qsp_e_in_7_ : nullptr, nullptr, eps_, xqp_, xdp_, cs);
                gemm({"qsp.w_en_shared", (qh + "steer_e").c_str()}, {qsp_en_shared_, qsp_e_lat_}, 7, cs, xqp_, xdp_);

                // Project hn_7 (7 rows) -> hn_shared (1024) + ctx_raw (512)
                df2_rms_quant(h_, f32(qh + "state_norm"), qsp_hn_7_, 7, kH, eps_, xqp_, xdp_, cs);
                gemm({"qsp.w_hn_shared", (qh + "ctx_mod").c_str()}, {qsp_hn_shared_, qsp_ctx_raw_}, 7, cs, xqp_, xdp_);

                const float* g_bias = f32("qsp.gate_biases") + (size_t) li * 512;
                const float* r_bias = f32("qsp.rec_biases") + (size_t) std::max(0, li - 1) * 512;
                uint8_t* xq_st = static_cast<uint8_t*>(xqp_) + 7 * 512;
                float*   xd_st = xdp_ + 7 * (512 / 32);
                dsp2_qsp_spine7(qsp_hn_shared_, qsp_ctx_raw_, qsp_en_shared_, qsp_e_lat_,
                                qsp_u_spine_, g_bias, r_bias, nullptr, nullptr, li > 0, cs,
                                xqp_, xdp_, xq_st, xd_st);

                gemm({(qh + "write_proj").c_str()}, {qsp_wproj_}, 7, cs, xqp_, xdp_);
                gemm({(qh + "steer_out").c_str()}, {qsp_q_steer_}, 7, cs, xq_st, xd_st);

                // Run rms_writeback AFTER steer_out so it quantizes next layer's hn_ directly into (xqp_, xdp_)!
                const std::string next_ln = "l." + std::to_string(li + 1) + ".in_ln";
                dsp2_qsp_rms_writeback(h_, qsp_wproj_, ctx_deltas_ + (size_t) (li + 1) * kH,
                                       f32("ctx.gates") + (size_t) (li + 1) * kH, d_valid,
                                       f32(next_ln), write_scales_[li], eps_, h_, hn_, cs, xqp_, xdp_);
                pend(9);
            }

            if (capture_dbg && dbg_h_layers_) {
                cudaMemcpyAsync(dbg_h_layers_ + (size_t) li * 7 * kH, h_, 7 * kH * sizeof(float), cudaMemcpyDeviceToDevice, cs);
            }
        }

        // ---- 3. Pass-1 Full-Vocab LM Head + 2-Stage Top-K Shortlist ----
        // hn_ now holds h_raw = RMSNorm(h, norm.weight) [7, 2048]
        if (head_type_ == 30) {
            err = "dspine2: BF16 native_mmvq not supported; pass Q8_0/Q5_K/Q6_K head";
            return false;
        }
        const int p1_v = p1_head_ != nullptr ? (int) n_p1_ : (p1_prefix_ > 0 ? p1_prefix_ : vocab_);
        if (p1_head_q4_ != nullptr && !capture_dbg) {
            Df2Mat m_p1{p1_head_q4_, p1_logits_, p1_v};
            dsp2_gemm_q4(&m_p1, 1, xqp_, xdp_, kH, kProposals, cs);
        } else {
            native_quantize_q8_1(hn_, xq_head_, kH, kProposals, cs);
            const void* p1_w = p1_head_ != nullptr ? (const void*) p1_head_ : head_w_;
            if (native_mmvq_il_supported(head_type_, kProposals, p1_v)) {
                native_q8_1_interleave(xq_head_, xil_head_, kH, kProposals, cs);
                native_mmvq_il(head_type_, p1_w, xq_head_, xil_head_, p1_logits_, kH, p1_v, kProposals, cs);
            } else {
                native_mmvq(head_type_, p1_w, xq_head_, p1_logits_, kH, p1_v, kProposals, cs);
            }
        }
        pend(10);
        if (p1_prefix_ > 0 && !capture_dbg) {
            kernels::copy_i32_from_mapped(d_p1_extra_, m_p1_extra_, 64, cs);
        }
        dsp2_vocab_topk(p1_logits_, p1_v, k_cand_, topk_s1_v_, topk_s1_i_, p1_cand_ids_, cs,
                        p1_head_ != nullptr ? dvocab_ : nullptr,
                        (p1_prefix_ > 0 && !capture_dbg) ? d_p1_extra_ : nullptr,
                        (p1_prefix_ > 0 && !capture_dbg) ? (d_meta_ + 11) : nullptr);
        pend(11);

        // ---- 4. 7-Step Sequential Causal Tail Corrector (zero standalone quant_rows!) ----
        uint8_t* xq_tcat = static_cast<uint8_t*>(xqp_) + 4096;
        float*   xd_tcat = xdp_ + 128;
        // Tail early exit: from step 1 on, the step's heavy launches (GEMMs, candidate rescoring) read the stop flag the
        // previous step's cand_argmax raises once the running draft confidence falls below the host's threshold.
        struct StopReset { ~StopReset() { kernels::df2_gemm_set_stop(nullptr); kernels::dsp2_set_stop(nullptr); } } stop_reset;
        for (int s = 0; s < kProposals; ++s) {
            const int32_t* stp = s > 0 ? d_meta_ + 4 : nullptr;
            kernels::df2_gemm_set_stop(stp);
            kernels::dsp2_set_stop(stp);
            dsp2_tail_innov_prep(s == 0 ? d_anc_tok : tail_cur_tok_, emb_type_, emb_w_, emb_rb_,
                                 head_type_, head_w_, head_rb_,
                                 qsp_e_in_7_ + (size_t) s * kH, qsp_u_spine_ + (size_t) s * 512,
                                 f32("tail.embed_norm"), f32("tail.lm_norm"),
                                 f32("tail.innov_norm"), f32("tail.spine_norm"),
                                 nullptr, nullptr, vocab_, eps_, cs,
                                 xq_tcat, xd_tcat, xqp_, xdp_);
            gemm({"tail.innov_down"}, {tail_innov_lat_}, 1, cs, xqp_, xdp_);
            dsp2_bf16_gemm(bf16("tail.innov_up"), tail_innov_lat_, tail_in_delta_, 384, kH, 1, /*silu=*/1, /*add=*/false, cs);
            dsp2_tail_innov_finish(hn_ + (size_t) s * kH, tail_in_delta_, f32("tail.h_norm"),
                                   tail_h_base_, nullptr, eps_, cs, xq_tcat, xd_tcat);

            gemm({"tail.gate_proj", "tail.up_proj"}, {tail_gate_, tail_up_}, 1, cs, xq_tcat, xd_tcat);
            dsp2_tail_swiglu_quant(tail_gate_, tail_up_, kH, xqp_, xdp_, cs);
            gemm({"tail.down_proj"}, {tail_sw_delta_}, 1, cs, xqp_, xdp_);

            dsp2_tail_add_rmsnorm(tail_h_base_, tail_sw_delta_, f32("tail.pfx_norm"),
                                  tail_m_, nullptr, eps_, cs, xqp_, xdp_);
            gemm({"tail.pfx_q", "tail.pfx_k", "tail.pfx_v"}, {tail_q_, tail_k_, tail_v_}, 1, cs, xqp_, xdp_);
            dsp2_tail_pfx7_attn(tail_q_, tail_k_, tail_v_, tail_k_buf_, tail_v_buf_, nullptr, s, cs, xqp_, xdp_);
            gemm({"tail.pfx_o"}, {tail_pfx_delta_}, 1, cs, xqp_, xdp_);

            if (capture_dbg && dbg_tail_h_finals_) {
                dsp2_add_f32(tail_m_, tail_pfx_delta_, dbg_tail_h_finals_ + (size_t) s * kH, kH, cs);
            }
            pend(12);

            dsp2_head_gather_dot(head_type_, head_w_, head_rb_, tail_m_, tail_pfx_delta_,
                                 p1_cand_ids_ + (size_t) s * k_cand_, nullptr, -1.0e30f, tail_cand_sc_,
                                 1, k_cand_, vocab_, kH, tail_cur_tok_, m_out_ + s, cs,
                                 reinterpret_cast<float*>(m_out_ + 8) + s, d_meta_, m_out_ + 15, s);
            pend(13);
        }
        if (prof) ++prof_rounds_;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dspine2Drafter::ensure_graph(std::string& err) {
    if (graph_exec_) return true;
    const Clock::time_point t0 = Clock::now();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "dspine2: begin capture failed";
        return false;
    }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 12, cs_);
    const bool ok = record_step(cs_, err, /*capture_dbg=*/false);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&graph_exec_, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dspine2: graph instantiate failed: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
    static const bool od_off = [] { const char* e = std::getenv("STRATA_DSP2_OD"); return e && e[0] == '0'; }();
    if (!od_off && own_dispatch_enabled()) {
        size_t nodes = 0;
        if (cudaGraphGetNodes(graph, nullptr, &nodes) != cudaSuccess) { nodes = 0; (void) cudaGetLastError(); }
        if (od_ == nullptr) od_ = new OwnDispatch(device_, cs_, /*sync_on_capture=*/true);
        od_->note(graph_exec_, nodes);
    }
#endif
    cudaGraphDestroy(graph);
    cudaGraphUpload(graph_exec_, cs_);
    cudaStreamSynchronize(cs_);
    ms_capture = ms_since(t0);
    std::fprintf(stderr, "strata dspine2: draft graph captured in %.1f ms (k_cand=%d)\n", ms_capture, k_cand_);
    return true;
}

bool Dspine2Drafter::draft(int32_t anc_tok, int64_t anc_pos, int32_t* out_toks,
                           cudaStream_t wait_stream, std::string& err, float* out_probs) {
    if (!bound_) { err = "dspine2: not bound"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();

    int32_t wait_target = 0;
    if (wait_stream && wait_stream != cs_) {
        if (overlap_ && d_ver_done_ != nullptr && pend_commit_.active) {
            // Overlap ver.commit() on wait_stream with commit_verify + Entry + L0 + L1 (~1.4 ms) on cs_:
            // wait_stream signals d_ver_done_ after ver.commit(); Layer 2 waits on device before reading gdn_state.
            wait_target = ++ver_seq_;
            kernels::dsp2_signal_seq(d_ver_done_, wait_target, wait_stream);
        } else {
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
            if (use_graph_ && od_ != nullptr) {
                const Clock::time_point tw0 = Clock::now();
                if (cudaStreamSynchronize(wait_stream) != cudaSuccess) {
                    err = std::string("dspine2 wait_stream sync: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                ms_wait += ms_since(tw0);
            } else
#endif
            {
                cudaEventRecord(ev_wait_, wait_stream);
                cudaStreamWaitEvent(cs_, ev_wait_, 0);
            }
        }
    }

    note_tokens(&anc_tok, 1);
    if (!ring_flush(cs_)) {
        err = std::string("dspine2 ring flush: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    h_meta_[0] = anc_tok;
    h_meta_[1] = (int32_t) anc_pos;
    h_meta_[2] = (anc_pos > 0) ? 1 : 0;
    std::memcpy(&h_meta_[3], &exit_conf_, sizeof(float));
    h_meta_[4] = 0;
    const float one = 1.0f;
    std::memcpy(&h_meta_[5], &one, sizeof(float));
    h_meta_[6] = wait_target;
    h_meta_[7] = pend_commit_.active ? 1 : 0;
    h_meta_[8] = pend_commit_.n_commit;
    h_meta_[9] = pend_commit_.new_seq_len;
    h_meta_[10] = pend_commit_.qsa_k_raw;
    h_meta_[11] = (p1_prefix_ > 0) ? p1_extra_cnt_ : 0;
    pend_commit_.active = false;
    h_out_[15] = kProposals;
    std::atomic_thread_fence(std::memory_order_seq_cst);

    if (use_graph_) {
        if (!ensure_graph(err)) return false;
        if (timing_) cudaEventRecord(ev_t0_, cs_);
#if defined(STRATA_USE_HIP) && !defined(_WIN32)
        cudaError_t oe = cudaSuccess;
        if (od_ != nullptr && od_->launch(graph_exec_, 0, oe, [this](cudaGraphExec_t x) { return x == graph_exec_; })) {
            if (oe != cudaSuccess) { err = std::string("dspine2 draft(od): ") + cudaGetErrorString(oe); return false; }
        } else
#endif
        if (cudaGraphLaunch(graph_exec_, cs_) != cudaSuccess) {
            err = std::string("dspine2 draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (timing_) cudaEventRecord(ev_t1_, cs_);
    } else {
        if (timing_) cudaEventRecord(ev_t0_, cs_);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 12, cs_);
        if (!record_step(cs_, err, /*capture_dbg=*/false)) return false;
        if (timing_) cudaEventRecord(ev_t1_, cs_);
    }

    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dspine2 draft sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int s = 0; s < kProposals; ++s) out_toks[s] = h_out_[s];
    const int n_valid = std::clamp<int>(h_out_[15], 1, kProposals);   // < 7: the Tail exited early (later drafts are stale)
    if (out_probs) {
        const float* hp = reinterpret_cast<const float*>(h_out_ + 8);
        for (int s = 0; s < kProposals; ++s) out_probs[s] = s < n_valid ? hp[s] : 0.0f;
    }
    if (n_valid < kProposals) { ++exit_rounds; exit_steps_skipped += kProposals - n_valid; }
    ms_draft += ms_since(t0);
    if (timing_) {
        float g = 0.0f;
        cudaEventElapsedTime(&g, ev_t0_, ev_t1_);
        ms_gpu += (double) g;
    }
    ++rounds;
    if (timing_ && (rounds % 500 == 0)) {
        std::fprintf(stderr, "strata dspine2: %lld rounds: wall %.3f ms (wait %.3f, gpu %.3f), tail_exit %.2f steps/rnd\n",
                     (long long) rounds, ms_draft / (double) rounds, ms_wait / (double) rounds,
                     ms_gpu / (double) rounds, (double) exit_steps_skipped / (double) rounds);
    }
    return true;
}

bool Dspine2Drafter::run_parity(int32_t anc_tok, int32_t anc_pos, int32_t valid_prev,
                                const float* h_prev, const float* aux_prev,
                                const float* bnd34, const float* bnd38, const uint8_t* bnd_valid,
                                const int32_t* qsa_sel_slots_5x2048, const int32_t* qsa_sel_cnts_5,
                                int32_t* out_toks_7, float* dbg_h_entry, float* dbg_h_layers_5,
                                float* dbg_h_raw, int32_t* dbg_p1_top16, float* dbg_tail_h_finals, std::string& err) {
    if (!bound_) { err = "dspine2: not bound"; return false; }
    const OnDevice on_device(device_);
    if (!dbg_h_entry_) cudaMalloc((void**) &dbg_h_entry_, 7 * kH * sizeof(float));
    if (!dbg_h_layers_) cudaMalloc((void**) &dbg_h_layers_, 5 * 7 * kH * sizeof(float));
    if (!dbg_tail_h_finals_) cudaMalloc((void**) &dbg_tail_h_finals_, 7 * kH * sizeof(float));

    cudaMemcpy(h_prev_, h_prev, kH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(aux_prev_, aux_prev, 5 * kH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(bnd34_, bnd34, 3 * kH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(bnd38_, bnd38, 3 * kH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(bnd_valid_, bnd_valid, 3, cudaMemcpyHostToDevice);
    cudaMemcpy(qsa_sel_slots_, qsa_sel_slots_5x2048, 5 * kKSel * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(qsa_sel_cnts_, qsa_sel_cnts_5, 5 * sizeof(int32_t), cudaMemcpyHostToDevice);

    h_meta_[0] = anc_tok;
    h_meta_[1] = anc_pos;
    h_meta_[2] = valid_prev;
    for (int i = 3; i < 12; ++i) h_meta_[i] = 0;   // parity: no early exit / wait / fused commit / extra
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 12, cs_);
    if (!record_step(cs_, err, /*capture_dbg=*/true)) return false;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dspine2 parity sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int s = 0; s < kProposals; ++s) out_toks_7[s] = h_out_[s];
    if (dbg_h_entry) cudaMemcpy(dbg_h_entry, dbg_h_entry_, 7 * kH * sizeof(float), cudaMemcpyDeviceToHost);
    if (dbg_h_layers_5) cudaMemcpy(dbg_h_layers_5, dbg_h_layers_, 5 * 7 * kH * sizeof(float), cudaMemcpyDeviceToHost);
    if (dbg_h_raw) cudaMemcpy(dbg_h_raw, hn_, 7 * kH * sizeof(float), cudaMemcpyDeviceToHost);
    if (dbg_p1_top16) {
        for (int s = 0; s < 7; ++s) {
            cudaMemcpy(dbg_p1_top16 + s * 16, p1_cand_ids_ + (size_t) s * k_cand_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost);
        }
    }
    if (dbg_tail_h_finals) cudaMemcpy(dbg_tail_h_finals, dbg_tail_h_finals_, 7 * kH * sizeof(float), cudaMemcpyDeviceToHost);
    return true;
}

}  // namespace strata::core
