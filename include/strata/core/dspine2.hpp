// include/strata/core/dspine2.hpp - Qwen4-35B-A3B-DSpine2-b8 speculative drafter on GPU (HIP/CUDA).
//
// Zero-draft-KV drafter: reads target's live QSA KV caches (layers 23, 27, 31, 35, 39) and
// target's live GDN SSM states (layers 34, 38) read-only, runs a 5-layer QSA + CLSM-GDN +
// QSP-Bridge backbone, Pass-1 full-vocab LM head + top-K shortlist, and a 7-step Causal Tail
// Corrector to propose 7 draft tokens per round (B_ver = 8).
#pragma once

#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dspine2.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;
class NativeEmbed;
class OwnDispatch;
struct WeightTable;

class Dspine2Drafter {
public:
    static constexpr int kBlockSize = 8;
    static constexpr int kProposals = 7;
    static constexpr int kLayers = 5;
    static constexpr int kH = 2048;
    static constexpr int kKSel = 2048;
    static constexpr int kWLoc = 512;

    Dspine2Drafter() = default;
    ~Dspine2Drafter();
    Dspine2Drafter(const Dspine2Drafter&) = delete;
    Dspine2Drafter& operator=(const Dspine2Drafter&) = delete;

    /// Load DSP2 v1 pack (tools/dspine2_pack.py) to GPU `device` and allocate workspace buffers.
    bool load(const std::string& path, int device, std::string& err);

    /// Bind target embedding, target native LM head, and target session state (QSA KV pools + GDN states).
    bool bind(const NativeEmbed* embed, const NativeHead* head, const SessionState* ss,
              const ModelGeometry* g, std::string& err);

    /// Low-level bind for standalone parity testing (no full engine / SessionState required).
    bool bind_raw(int emb_type, const void* emb_w, size_t emb_rb,
                  int head_type, const void* head_w, size_t head_rb, int vocab_size,
                  const kernels::QsaAttnPools qsa_pools[5], int qsa_page_size,
                  const float* gdn_state_34, const float* gdn_state_38, std::string& err);

    /// Reset per-conversation drafter context (`h_prev`, `aux_prev`, `gdn_bnd`, `qsa_sel`).
    void reset();

    /// Commit captured target states from a prefill chunk (last `n_rows` rows, `tap_dev` has 7 block-input taps:
    /// target layers [20, 24, 28, 32, 36, 34, 38], `head_mixed` optional if `first_window` runs last token).
    bool commit_prefill(const float* head_mixed_opt, const float* tap_dev, int n_rows, int64_t new_seq_len,
                        const int32_t* qsa_sel_5_opt, int64_t qsa_layer_stride, int64_t qsa_row_stride,
                        int qsa_k_raw, bool is_cont, cudaStream_t wait_stream, std::string& err);

    /// Bind verifier's fixed device output buffers so commit_verify can fuse directly into the draft graph
    /// and overlap with ver.commit() (zero host wait on wait_stream).
    void bind_verify_buffers(const float* head_mixed, const float* tap_dev,
                             const int32_t* qsa_sel_5, int64_t qsa_layer_stride, int64_t qsa_row_stride);

    /// Commit captured target states from a verify window (rows `0..n_commit-1` accepted, `new_seq_len = p + n_commit`).
    /// When `defer_to_draft` is true and verify buffers are bound, defers the copy into the immediately following draft() graph.
    bool commit_verify(const float* head_mixed, const float* tap_dev, int n_commit, int64_t new_seq_len,
                       const int32_t* qsa_sel_5, int64_t qsa_layer_stride, int64_t qsa_row_stride,
                       int qsa_k_raw, cudaStream_t wait_stream, std::string& err, bool defer_to_draft = false);

    /// Run one DSpine2-b8 draft round for anchor token `anc_tok` at position `anc_pos` (`= seq_len`).
    /// Writes 7 greedy draft token IDs to `out_toks[0..6]`.
    /// If `wait_stream != nullptr`, waits on `wait_stream` (via GPU event) so target's async verify commit
    /// (`gdn_state` update) is guaranteed visible before CLSM-GDN reads it.
    bool draft(int32_t anc_tok, int64_t anc_pos, int32_t* out_toks, cudaStream_t wait_stream, std::string& err,
               float* out_probs = nullptr);

    /// Standalone parity entry: load inputs directly into drafter state buffers, run forward, return checkpoints.
    bool run_parity(int32_t anc_tok, int32_t anc_pos, int32_t valid_prev,
                    const float* h_prev, const float* aux_prev,
                    const float* bnd34, const float* bnd38, const uint8_t* bnd_valid,
                    const int32_t* qsa_sel_slots_5x2048, const int32_t* qsa_sel_cnts_5,
                    int32_t* out_toks_7, float* dbg_h_entry, float* dbg_h_layers_5,
                    float* dbg_h_raw, int32_t* dbg_p1_top16, float* dbg_tail_h_finals, std::string& err);

    /// The 7 target layer IDs (pre-shift) for `--draft-tap block-input`:
    /// [19, 23, 27, 31, 35, 33, 37] -> Verifier/Prefill captures block-input of layers [20, 24, 28, 32, 36, 34, 38].
    static std::vector<int> tap_layers_block_input() { return {19, 23, 27, 31, 35, 33, 37}; }
    static std::vector<int> qsa_target_layers() { return {23, 27, 31, 35, 39}; }

    bool loaded() const { return blob_ != nullptr; }
    bool bound() const { return bound_; }
    uint64_t vram_bytes() const { return vram_; }
    int k_cand() const { return k_cand_; }
    void set_k_cand(int k) { if (k >= 16 && k <= 1944) k_cand_ = k; }
    /// Tail early exit: once the running product of the drafts' probabilities falls below `c` (the --draft-conf window
    /// rule) the remaining Tail steps are skipped on the device.  0 turns it off (all 7 drafts).
    void set_exit_conf(float c) { exit_conf_ = c > 0.0f ? c : 0.0f; }
    float exit_conf() const { return exit_conf_; }
    /// Pruned Pass-1 head (STRATA_DSP2_VOCAB=file of int32 token ids, STRATA_DSP2_RING=N slots, default 2048): the
    /// shortlist is drawn from the listed tokens + the control tokens + a ring of the latest context tokens outside the
    /// list (as DFlash2's draft head).  The Tail still rescores the candidates against the whole head.
    void note_tokens(const int32_t* tok, int64_t n);
    void note_tokens(const int64_t* tok, int64_t n);
    int64_t p1_rows() const { return p1_head_ ? n_p1_ : vocab_; }
    int64_t ring_moved = 0;           ///< ring rows scattered into the pruned head
    int64_t exit_rounds = 0;          ///< rounds the Tail exited early
    int64_t exit_steps_skipped = 0;   ///< Tail steps skipped over those rounds

    // Timing / stats
    int64_t rounds = 0;
    double ms_draft = 0.0;
    double ms_gpu = 0.0;
    double ms_wait = 0.0;
    double ms_capture = 0.0;
    void print_profile() const;

private:
    static constexpr int kProfBuckets = 14;
    bool profile_ = false;
    double prof_ms_[kProfBuckets] = {};
    int64_t prof_rounds_ = 0;
    cudaEvent_t prof_ev_[kProfBuckets + 1] = {};
    void prof_mark(int idx, cudaStream_t cs);
    void prof_accum(int b, cudaEvent_t a, cudaEvent_t e);
    struct Tensor {
        std::string name, dtype;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
    };

    const Tensor& find(const std::string& name) const;
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    const uint16_t* bf16(const std::string& name) const { return reinterpret_cast<const uint16_t*>(blob_ + find(name).off); }
    const int32_t* i32(const std::string& name) const { return reinterpret_cast<const int32_t*>(blob_ + find(name).off); }
    const uint8_t* u8(const std::string& name) const { return blob_ + find(name).off; }
    kernels::Df2Mat mat(const std::string& name, float* out) const;
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs,
              const void* xq, const float* xd) const;

    bool alloc(std::string& err);
    bool setup_p1_vocab(std::string& err);
    bool ring_flush(cudaStream_t s);
    uint8_t* p1_head_ = nullptr;          ///< pruned Pass-1 head rows (n_p1_ x head_rb_), nullptr: the whole head
    int32_t* dvocab_ = nullptr;           ///< row -> token id of p1_head_
    int64_t n_p1_ = 0, p1_static_ = 0, ring_cap_ = 0, ring_next_ = 0;
    std::vector<int32_t> slot_of_, slot_tok_, ring_pend_;
    int32_t* h_pairs_ = nullptr;          ///< pinned, mapped (slot, token) pairs for the ring scatter
    int32_t* d_pairs_ = nullptr;
    cudaEvent_t ring_done_ = nullptr;
    // Zero-VRAM Pass-1 prefix head + 64-slot extra token ring (control + recent out-of-prefix tokens)
    int p1_prefix_ = 0;
    int32_t* h_p1_extra_ = nullptr;       ///< mapped pinned [64]
    int32_t* m_p1_extra_ = nullptr;
    int32_t* d_p1_extra_ = nullptr;       ///< device [64]
    int p1_extra_cnt_ = 0, p1_extra_next_ = 0;
    // Device-side ver.commit() overlap + fused commit_verify
    bool overlap_ = true;
    int32_t* d_ver_done_ = nullptr;       ///< device sequence counter written on wait_stream after ver.commit()
    int32_t ver_seq_ = 0;
    const float* ver_head_mixed_ = nullptr;
    const float* ver_tap_dev_ = nullptr;
    const int32_t* ver_qsa_sel_5_ = nullptr;
    int64_t ver_qsa_lstride_ = 0, ver_qsa_rstride_ = 0;
    struct PendingCommit { bool active = false; int n_commit = 0; int32_t new_seq_len = 0; int qsa_k_raw = 0; } pend_commit_;
    bool record_step(cudaStream_t cs, std::string& err, bool capture_dbg = false);
    bool ensure_graph(std::string& err);

    int device_ = -1;
    bool bound_ = false;
    uint64_t vram_ = 0;
    int vocab_ = 248320;
    float eps_ = 1e-6f;
    float theta_ = 1e7f;
    int k_cand_ = 1024;
    float exit_conf_ = 0.0f;
    int k_sel_ = kKSel;
    int w_loc_ = kWLoc;

    // Pack weights in VRAM
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    float betas_[4] = {};
    float write_scales_[4] = {};
    float steer_scales_[4] = {};

    // Target bindings (non-owning)
    int emb_type_ = -1;
    const void* emb_w_ = nullptr;
    size_t emb_rb_ = 0;
    int head_type_ = -1;
    const void* head_w_ = nullptr;
    size_t head_rb_ = 0;
    kernels::QsaAttnPools qsa_pools_[5]{};
    int qsa_page_size_ = 64;
    const float* gdn_state_34_ = nullptr;
    const float* gdn_state_38_ = nullptr;

    // Pre-extracted QSP core tables (8192 rows)
    uint8_t* lm_core_q8_ = nullptr;      ///< tiled Q8_0 or Q4_0 [8192, 2048] (~17 or 9 MiB)
    bool lm_core_is_q4_ = false;
    uint8_t* p1_head_q4_ = nullptr;      ///< optional tiled Q4_0 Pass-1 prefix head (STRATA_DSP2_P1_Q4=1)
    uint16_t* emb_core_bf16_ = nullptr;  ///< BF16 [8192, 2048] (~32 MiB)

    // Persistent per-conversation drafter state (GPU)
    float* h_prev_ = nullptr;            ///< [2048]
    float* aux_prev_ = nullptr;          ///< [5, 2048]
    float* bnd34_ = nullptr;             ///< [3, 2048]
    float* bnd38_ = nullptr;             ///< [3, 2048]
    uint8_t* bnd_valid_ = nullptr;       ///< [3]
    int32_t* qsa_sel_slots_ = nullptr;   ///< [5, 2048]
    int32_t* qsa_sel_cnts_ = nullptr;    ///< [5]

    // Mapped host<->device control & output
    int32_t* h_meta_ = nullptr;          ///< [0]=anc_tok, [1]=anc_pos, [2]=valid_prev
    int32_t* m_meta_ = nullptr;
    int32_t* d_meta_ = nullptr;          ///< device copy updated inside graph
    int32_t* h_out_ = nullptr;           ///< [0..6]=out_toks, [8..14]=draft probs (float bits)
    int32_t* m_out_ = nullptr;

    // Workspace buffers (all fixed addresses for HIP Graph capture)
    void* xqp_ = nullptr;                ///< planar Q8 activation [8, 12288]
    float* xdp_ = nullptr;               ///< planar Q8 scales [8, 384]
    void* xq_head_ = nullptr;            ///< Q8_1 activations for Pass-1 NativeHead [7, 2048]
    void* xil_head_ = nullptr;           ///< interleaved Q8_1 for native_mmvq_il [7, 2048]

    // Entry scratch
    float* raw_e_a_ = nullptr;           ///< [2048]
    float* aux_cat_ = nullptr;           ///< [10240]
    float* aux_lat_ = nullptr;           ///< [512]
    float* h_fused_ = nullptr;           ///< [2048]
    float* mtp_cat_ = nullptr;           ///< [4096]
    float* si_cat_ = nullptr;            ///< [4096]
    float* anc_rms_ = nullptr;           ///< [1]
    float* mtp_delta_ = nullptr;         ///< [2048]
    float* si_lat_ = nullptr;            ///< [3072]
    float* tail_delta_ = nullptr;        ///< [6, 2048]
    float* taps6_flat_ = nullptr;        ///< [12288]
    float* base_ctx_ = nullptr;          ///< [2048]
    float* res_ctx5_ = nullptr;          ///< [5, 2048]
    float* ctx5_n_ = nullptr;            ///< [5, 2048]
    float* ctx_deltas_ = nullptr;        ///< [5, 2048]

    // Backbone scratch
    float* h_ = nullptr;                 ///< [7, 2048]
    float* hn_ = nullptr;                ///< [7, 2048]
    float* hn_conv_ = nullptr;           ///< [7, 2048]
    float* hq_in_ = nullptr;             ///< [7, 2048]
    float* hkv_in_ = nullptr;            ///< [7, 2048]
    float* conv_dyn_ = nullptr;          ///< [7, 512]
    float* q_raw_ = nullptr;             ///< [7, 8192]
    float* k_raw_ = nullptr;             ///< [7, 512]
    float* v_raw_ = nullptr;             ///< [7, 512]
    float* q_rot_ = nullptr;             ///< [7, 16, 256]
    float* k_blk_ = nullptr;             ///< [7, 2, 256]
    float* v_blk_ = nullptr;             ///< [7, 2, 256]
    float* qsa_opart_ = nullptr;         ///< [2, SPLIT_K, 56, 256]
    float* qsa_lsepart_ = nullptr;       ///< [2, SPLIT_K, 56]
    float* ao_heads_ = nullptr;          ///< [7, 4096]
    float* qsa_stats_ = nullptr;         ///< [7, 32]
    float* ao_ = nullptr;                ///< [7, 2048]
    float* o_adapt_lat_ = nullptr;       ///< [7, 256]
    float* mlp_gate_ = nullptr;          ///< [7, 6144]
    float* mlp_up_ = nullptr;            ///< [7, 6144]
    float* mlp_out_ = nullptr;           ///< [7, 2048]

    // CLSM GDN scratch
    float* gdn_q_d_ = nullptr;           ///< [7, 2048]
    float* gdn_z_d_ = nullptr;           ///< [7, 4096]
    float* gdn_kv_d_ = nullptr;          ///< [7, 6144]
    float* gdn_ab_d_ = nullptr;          ///< [7, 64]
    float* gdn_q_bnd_ = nullptr;         ///< [3, 2048]
    float* gdn_kv_bnd_ = nullptr;        ///< [3, 6144]
    float* gdn_q_hv_ = nullptr;          ///< [32, 7, 128]
    float* gdn_k_hv_ = nullptr;          ///< [32, 7, 128]
    float* gdn_v_hv_ = nullptr;          ///< [32, 7, 128]
    float* gdn_g_ = nullptr;             ///< [32, 7]
    float* gdn_beta_ = nullptr;          ///< [32, 7]
    float* gdn_ogated_ = nullptr;        ///< [7, 4096]
    float* go_ = nullptr;                ///< [7, 2048]
    float* cg_h_down_ = nullptr;         ///< [7, 128]
    float* cg_lat_ = nullptr;            ///< [7, 128]
    float* cg_dyn_ = nullptr;            ///< [7, 2048]

    // QSP-Bridge scratch
    float* qsp_hq_n_ = nullptr;          ///< [6, 2048]
    float* qsp_read_gd_ = nullptr;       ///< [6, 768]
    float* qsp_logits_core_ = nullptr;   ///< [6, 8192]
    float* qsp_c_logits_ = nullptr;      ///< [6, 1024]
    int32_t* qsp_dyn_ids_ = nullptr;     ///< [6, 512]
    uint8_t* qsp_dyn_nov_ = nullptr;     ///< [6, 512]
    float* qsp_logits_dyn_ = nullptr;    ///< [6, 512]
    float* qsp_p_core_ = nullptr;        ///< [6, 8192]
    float* qsp_p_dyn_ = nullptr;         ///< [6, 512]
    int32_t* qsp_act_cnt_ = nullptr;     ///< [6]
    int32_t* qsp_act_idx_ = nullptr;     ///< [6, 8192]
    float* qsp_act_p_ = nullptr;         ///< [6, 8192]
    float* qsp_e_pred_ = nullptr;        ///< [6, 2048]
    float* qsp_e_in_7_ = nullptr;        ///< [7, 2048]
    float* qsp_en_7_ = nullptr;          ///< [7, 2048]
    float* qsp_hn_7_ = nullptr;          ///< [7, 2048]
    float* qsp_en_shared_ = nullptr;     ///< [7, 2048]
    float* qsp_e_lat_ = nullptr;         ///< [7, 512]
    float* qsp_hn_shared_ = nullptr;     ///< [7, 1024]
    float* qsp_ctx_raw_ = nullptr;       ///< [7, 512]
    float* qsp_u_spine_ = nullptr;       ///< [7, 512]
    float* qsp_u_mod_ = nullptr;         ///< [7, 512]
    float* qsp_steer_in_ = nullptr;      ///< [7, 1024]
    float* qsp_wproj_ = nullptr;         ///< [7, 2048]
    float* qsp_q_steer_ = nullptr;       ///< [7, 2048]

    // Pass-1 LM head + Top-K + 7-Step Tail Corrector scratch
    float* p1_logits_ = nullptr;         ///< [7, vocab_] (~6.6 MiB)
    float* topk_s1_v_ = nullptr;         ///< [7, 2048]
    int32_t* topk_s1_i_ = nullptr;       ///< [7, 2048]
    int32_t* p1_cand_ids_ = nullptr;     ///< [7, 2048]
    int32_t* tail_cur_tok_ = nullptr;    ///< [1]
    float* tail_cat_ = nullptr;          ///< [6144]
    float* tail_innov_cat_ = nullptr;    ///< [2560]
    float* tail_innov_lat_ = nullptr;    ///< [384]
    float* tail_in_delta_ = nullptr;     ///< [2048]
    float* tail_h_base_ = nullptr;       ///< [2048]
    float* tail_gate_ = nullptr;         ///< [2048]
    float* tail_up_ = nullptr;           ///< [2048]
    float* tail_sw_delta_ = nullptr;     ///< [2048]
    float* tail_m_ = nullptr;            ///< [2048]
    float* tail_mn_ = nullptr;           ///< [2048]
    float* tail_q_ = nullptr;            ///< [2048]
    float* tail_k_ = nullptr;            ///< [2048]
    float* tail_v_ = nullptr;            ///< [2048]
    float* tail_k_buf_ = nullptr;        ///< [16, 7, 128]
    float* tail_v_buf_ = nullptr;        ///< [16, 7, 128]
    float* tail_ao_ = nullptr;           ///< [2048]
    float* tail_pfx_delta_ = nullptr;    ///< [2048]
    float* tail_cand_sc_ = nullptr;      ///< [2048]

    // Optional debug buffers (allocated only during run_parity)
    float* dbg_h_entry_ = nullptr;
    float* dbg_h_layers_ = nullptr;
    float* dbg_tail_h_finals_ = nullptr;

    // Streams, events, HIP Graph, OwnDispatch
    cudaStream_t cs_ = nullptr;
    cudaEvent_t ev_wait_ = nullptr;
    cudaEvent_t ev_t0_ = nullptr;
    cudaEvent_t ev_t1_ = nullptr;
    bool timing_ = false;
    bool use_graph_ = true;
    cudaGraphExec_t graph_exec_ = nullptr;
    OwnDispatch* od_ = nullptr;
};

}  // namespace strata::core
