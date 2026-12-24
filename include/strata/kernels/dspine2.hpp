// include/strata/kernels/dspine2.hpp - HIP/CUDA kernels for Qwen4-35B-A3B-DSpine2-b8 drafter.
//
// All launches are asynchronous on the given stream, allocate nothing, carry STRATA_KACQ() for
// OwnDispatch compatibility, and are CUDA/HIP-graph-capturable (batch=1 solo decode, B=7 proposals).
#pragma once

#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kDsp2Proposals = 7;
constexpr int kDsp2H = 2048;
constexpr int kDsp2NH = 16;
constexpr int kDsp2NKV = 2;
constexpr int kDsp2HD = 256;
constexpr int kDsp2RotDim = 64;
constexpr int kDsp2GdnHV = 32;
constexpr int kDsp2GdnHK = 16;
constexpr int kDsp2QspCoreK = 8192;
constexpr int kDsp2QspDynK = 512;
constexpr int kDsp2QsaSplitK = 16;

// ---- Small-K BF16 GEMM (n_in in {128, 256, 384}, n_out = 2048, ncols = 1..7)
// act_mode: 0 = plain x, 1 = silu(x), 2 = silu(x[0..n_in-1]) * x[n_in..2*n_in-1] (SwiGLU)
void dsp2_bf16_gemm(const uint16_t* w_bf16, const float* x, float* y, int n_in, int n_out, int ncols,
                    int act_mode, bool add_to_y, void* stream);

// ---- Elementwise helpers & batched Q8 GEMV
void dsp2_silu_f32(const float* x, float* y, int n, void* stream);
void dsp2_silu_quant(const float* x, int K, int rows, void* xq, float* xd, void* stream);
void dsp2_gemv_batched_q8(const void* const* w_ptrs, float* const* y_ptrs, int n_batch,
                          const void* xq, const float* xd, int n_in, int n_out, void* stream);
void dsp2_gemv_batched_q4(const void* const* w_ptrs, float* const* y_ptrs, int n_batch,
                          const void* xq, const float* xd, int n_in, int n_out, void* stream);
void dsp2_quant_rows_dup(const float* x, int K, int ncols, void* xq1, float* xd1,
                         void* xq2_opt, float* xd2_opt, void* stream);
void dsp2_add_f32(const float* a, const float* b, float* y, int n, void* stream);
void dsp2_f32_to_bf16(const float* x, uint16_t* y, int64_t n, void* stream);
void dsp2_rmsnorm_f32(const float* x, const float* w, float* y, int rows, int D, float eps, void* stream);
void dsp2_swiglu_f32(const float* gu, float* y, int rows, int d_ff, void* stream);

// ---- Stage 1: Entry & 5-Layer Target Context Conditioning
void dsp2_aux5_rmsnorm(const float* aux_prev, const int32_t* valid_prev, const float* aux_norms5,
                       float* aux_cat_10240, float eps, void* stream,
                       void* xq = nullptr, float* xd = nullptr);

void dsp2_entry_dual_eh_norm(const float* raw_e_a, const float* h_fused, const int32_t* valid_prev,
                             const float* mtp_ew, const float* mtp_hw, const float* si_ew, const float* si_hw,
                             float* mtp_cat_4096, float* si_cat_4096, float* anc_rms_out, float eps, void* stream,
                             void* xq_mtp = nullptr, float* xd_mtp = nullptr,
                             void* xq_si = nullptr, float* xd_si = nullptr);

void dsp2_ctx_prepare(const float* aux_prev, const float* h_prev, const int32_t* valid_prev,
                      const float* fusion_probs_5x6, float* taps6_flat_12288, float* res_ctx5, void* stream,
                      void* xq = nullptr, float* xd = nullptr);

void dsp2_ctx5_add_rmsnorm(const float* base_ctx, const float* res_ctx5, const float* ctx_norm_w,
                           float* ctx5_n, float eps, void* stream,
                           void* xq = nullptr, float* xd = nullptr);

void dsp2_slot_init_assemble(const float* raw_e_a, const float* mtp_delta, const float* mtp_gate,
                             const float* tail_delta_6, const float* slot_embed_6, const float* anc_rms,
                             const int32_t* valid_prev, const float* ctx0, const float* ctx0_gate,
                             const float* in_ln0, float* h_out_7, float* hn0_out_7,
                             float eps, void* stream,
                             void* xq = nullptr, float* xd = nullptr);

// ---- Dynamic 2-Tap Sublayer Conv + Optional Q-Steer
void dsp2_conv2_prep_steer(const float* hn, const float* c_dyn, const float* base4,
                           const float* q_steer, float steer_scale,
                           float* hn_conv, float* hq_out, float* hkv_out, void* stream,
                           void* xq0 = nullptr, float* xd0 = nullptr,
                           void* xq1 = nullptr, float* xd1 = nullptr);

void dsp2_conv2_finish_add_rmsnorm(const float* sub, const float* c_dyn, const float* base4, const float* res,
                                   const float* norm_w, float* h_out, float* hn_out, float eps, void* stream,
                                   void* xq = nullptr, float* xd = nullptr);

// ---- Stage 2A: QSA Reader (Partial RoPE 64 + Split-K Indirect Paged Target KV + 7x7 Block + Sink)
void dsp2_qsa_qkv_prep(const float* q_in_8192, const float* k_in_512, const float* v_in_512,
                       const int32_t* anc_pos, float theta,
                       const float* q_norm_1p, const float* q_scale_1p, const float* k_norm_1p,
                       float* q_rot_7x16x256, float* k_blk_7x2x256, float* v_blk_7x2x256,
                       float eps, void* stream);

void dsp2_qsa_splitk_attn(const float* q_rot, const QsaAttnPools& pools, int page_size,
                          const int32_t* sel_slots, const int32_t* sel_cnt,
                          float* o_part, float* lse_part, int split_k, void* stream);

void dsp2_qsa_combine_blk7_sink_gate(const float* q_rot, const float* k_blk, const float* v_blk,
                                     const float* q_in_raw_8192, const float* o_part, const float* lse_part,
                                     const float* sink_logits, float* ao_heads_7x4096, float* qsa_stats_7x32,
                                     int split_k, void* stream,
                                     void* xq = nullptr, float* xd = nullptr);

// ---- Stage 2B: CLSM GDN Reader (layers 2, 3, 4)
void dsp2_gdn_conv4_prep(const float* q_draft_7x2048, const float* kv_draft_7x6144, const float* ab_draft_7x64,
                         const float* q_bnd_3x2048, const float* kv_bnd_3x6144, const uint8_t* bnd_valid_3,
                         const float* conv_w, const float* dt_bias, const float* a_log,
                         float* q_hv_32x7x128, float* k_hv_32x7x128, float* v_hv_32x7x128,
                         float* g_32x7, float* beta_32x7, bool is_wy, void* stream);

// Reads Strata's target GDN state [K=128, HV_gguf=32, V=128] with exact GGUF head map
// hv_gguf = (hv_hf & 1) * 16 + (hv_hf >> 1) (read-only, never modifies target state!).
void dsp2_gdn_state_wy7_gated_norm(const float* q_hv, const float* k_hv, const float* v_hv,
                                   const float* g_in, const float* beta_in, const float* z_in_7x4096,
                                   const float* ssm_state_strata, const int32_t* valid_prev,
                                   const float* norm_w_128, float* o_out_7x4096,
                                   float eps, bool is_wy, void* stream,
                                   void* xq = nullptr, float* xd = nullptr);

void dsp2_clsm_gate_lat(const float* h_down_7x128, const float* qsa_stats_7x32,
                        const float* s_down_w_128x32, const float* s_down_b_128,
                        float* lat_7x128, void* stream);

void dsp2_clsm_gate_apply_add(float* ao_7x2048, const float* go_7x2048, const float* dyn_7x2048,
                              const float* base_scale_2048, void* stream);

// ---- Stage 2D: QSP-Bridge (4 hops)
void dsp2_qsp_top2_clusters(const float* c_logits_6x1024, const int32_t* cluster_token_ids,
                            const uint8_t* cluster_is_novel, int32_t* dyn_ids_6x512,
                            uint8_t* dyn_nov_6x512, void* stream);

// Universal quantized row gather-dot against NativeHead (supports Q5_K=13, Q6_K=14, Q8_0=8, Q4_K=12, BF16=30, F32=0).
// If out_argmax_tok != nullptr (n_rows == 1), also writes argmax token to *out_argmax_tok and *out_toks_slot.
// If out_prob_slot != nullptr, also writes the argmax's softmax probability over the K candidates.
void dsp2_head_gather_dot(int head_type, const void* head_w, size_t row_bytes,
                          const float* x, const float* x2_opt, const int32_t* ids, const uint8_t* mask_opt,
                          float neg_fill, float* out_scores, int n_rows, int K, int V, int H,
                          int32_t* out_argmax_tok, int32_t* out_toks_slot, void* stream,
                          float* out_prob_slot = nullptr, int32_t* exit_meta = nullptr,
                          int32_t* exit_nvalid = nullptr, int step = 0);
// Tail early exit: dsp2_bf16_gemm / dsp2_head_gather_dot launches recorded while set read *stop on the device
// and exit when it is non-zero.  nullptr (the default) turns it off.
void dsp2_set_stop(const int32_t* stop);

// Dequantize one row of NativeHead (or NativeEmbed) into f32[H] on device.
void dsp2_gguf_gather_row(int gguf_type, const void* table, size_t row_bytes, const int32_t* tok_ptr,
                          int V, int H, float* out_f32, void* stream);

// Extract `n_rows` rows (`ids[0..n_rows-1]`) from a GGUF-typed matrix into contiguous GGUF Q8_0 blocks (for bind()).
void dsp2_gguf_extract_q8_0(int gguf_type, const void* table, size_t row_bytes, const int32_t* ids,
                            int n_rows, int V, int H, void* out_q8_0_blocks, void* stream);
// Extract n_rows (ids[0..n_rows-1], or 0..n_rows-1 if ids==nullptr) directly into tiled Q4_0 (qs + dpl).
void dsp2_gguf_extract_q4_0_tiled(int gguf_type, const void* table, size_t row_bytes, const int32_t* ids_opt,
                                  int n_rows, int V, int H, void* out_q4_tiled, void* stream);

// Extract `n_rows` rows (`ids[0..n_rows-1]`) from a GGUF-typed matrix into contiguous BF16 (for emb_core at bind()).
void dsp2_gguf_extract_bf16(int gguf_type, const void* table, size_t row_bytes, const int32_t* ids,
                            int n_rows, int V, int H, uint16_t* out_bf16, void* stream);

void dsp2_qsp_softmax(const float* logits_core_6x8192, const float* logits_dyn_6x512, float beta,
                      float* p_core_6x8192, float* p_dyn_6x512, void* stream);

// Sparse-accelerated p_core @ emb_core_bf16 -> e_pred[6, 2048] (skips p <= 1e-6).
void dsp2_qsp_core_emb(const float* p_core_6x8192, const uint16_t* emb_core_bf16,
                       int32_t* active_cnt_6, int32_t* active_idx_6x8192, float* active_p_6x8192,
                       float* e_pred_6x2048, void* stream);

// Sparse-accelerated p_dyn @ embed_table[dyn_ids] += e_pred[6, 2048] (skips p <= 1e-6).
void dsp2_qsp_dyn_emb_acc(int emb_type, const void* emb_table, size_t emb_row_bytes,
                          const float* p_dyn_6x512, const int32_t* dyn_ids_6x512,
                          float* e_pred_6x2048, int V, int H, void* stream);

void dsp2_qsp_assemble_e7(const float* raw_e_a, const float* e_pred_6, float* e_in_7, void* stream);
// Fused qsp_assemble_e7 + RMSNorm(emb_norm) + planar Q8 quantize (7 rows)
void dsp2_qsp_assemble_rms_quant(const float* raw_e_a, const float* e_pred_6, const float* emb_norm,
                                 float* e_in_7_opt, float* en_7_opt, float eps,
                                 void* xq, float* xd, void* stream);

void dsp2_qsp_spine7(const float* hn_shared_7x1024, const float* ctx_raw_7x512,
                     const float* en_shared_7x2048, const float* e_lat_7x512,
                     float* u_spine_7x512, const float* gate_bias_512, const float* rec_bias_512,
                     float* u_mod_7x512, float* steer_in_7x1024, bool has_uprev, void* stream,
                     void* xq_u = nullptr, float* xd_u = nullptr,
                     void* xq_st = nullptr, float* xd_st = nullptr);

void dsp2_qsp_rms_writeback(const float* h_in_7, const float* wproj_7, const float* ctx_next,
                            const float* ctx_next_gate, const int32_t* valid_prev, const float* next_in_ln,
                            float write_scale, float eps, float* h_out_7, float* hn_out_7, void* stream,
                            void* xq = nullptr, float* xd = nullptr);

// ---- Stage 3: Pass-1 Full-Vocab Top-K (2-Stage Exact Top-K up to 1944)
// idmap (optional, V entries): row -> token id (a pruned Pass-1 head's rows); the candidates come out as token ids.
// extra_ids (optional): up to 64 extra token IDs (control + recent out-of-prefix tokens) injected into
// the last *n_extra_ptr slots of out_cand_ids_7xk so Tail rescores them against the full head.
void dsp2_vocab_topk(const float* logits_7xV, int V, int k_cand,
                     float* stage1_v, int32_t* stage1_i, int32_t* out_cand_ids_7xk, void* stream,
                     const int32_t* idmap = nullptr, const int32_t* extra_ids = nullptr,
                     const int32_t* n_extra_ptr = nullptr);

// ---- Stage 4: 7-Step Causal Tail Corrector
void dsp2_tail_innov_prep(const int32_t* cur_tok, int emb_type, const void* emb_w, size_t emb_rb,
                          int head_type, const void* head_w, size_t head_rb,
                          const float* eh_s, const float* u_s,
                          const float* tail_en_w, const float* tail_ln_w,
                          const float* innov_norm_w, const float* spine_norm_w,
                          float* cat_6144, float* innov_cat_2560, int V, float eps, void* stream,
                          void* xq_cat = nullptr, float* xd_cat = nullptr,
                          void* xq_innov = nullptr, float* xd_innov = nullptr);

void dsp2_tail_innov_finish(const float* hs, const float* in_delta, const float* tail_hn_w,
                            float* h_base_out, float* cat_6144, float eps, void* stream,
                            void* xq_cat = nullptr, float* xd_cat = nullptr);

void dsp2_tail_add_rmsnorm(const float* a, const float* b, const float* nw,
                           float* sum_out, float* norm_out, float eps, void* stream,
                           void* xq = nullptr, float* xd = nullptr);

void dsp2_tail_swiglu_quant(const float* gate, const float* up, int I, void* xq, float* xd, void* stream);
void dsp2_tail_pfx7_attn(const float* q, const float* k, const float* v,
                         float* k_buf_16x7x128, float* v_buf_16x7x128,
                         float* ao_out_2048, int step_s, void* stream,
                         void* xq = nullptr, float* xd = nullptr);

// ---- State Commit Kernels (Target -> Drafter, zero host sync)
// taps_row_stride = 7 * 2048 (slots 0..4 = aux_prev[20,24,28,32,36], slot 5 = gdn34, slot 6 = gdn38)
void dsp2_commit_states(const float* head_mixed, const float* tap_dev, int n_taps,
                        int aux_slot0, int bnd34_slot, int bnd38_slot,
                        int n_commit, int64_t new_seq_len, bool is_prefill_cont,
                        float* h_prev_out, float* aux_prev_out,
                        float* bnd34_out, float* bnd38_out, uint8_t* bnd_valid_out,
                        void* stream);

// Normalize 5 QSA layers' target selection slots (raw_sel_5: [5, T_cap, sel_cap]) for row `last_off`
// into drafter's `qsa_sel_slots[5, k_sel]` and `qsa_sel_cnts[5]`.
void dsp2_normalize_qsa_slots(const int32_t* raw_sel_5, int64_t layer_stride, int64_t row_stride,
                              int last_off, int k_raw, int64_t seq_len, int k_sel, int w_loc,
                              int32_t* out_slots_5, int32_t* out_cnts_5, void* stream);


// ---- Tiled Q4_0 dp4a GEMM (shares planar int8+f32 activation buffer with df2_gemm)
void dsp2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream);
void dsp2_gemm_q4(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream);

// ---- Device-side ver.commit() overlap + fused graph-internal commit_verify
void dsp2_signal_seq(int32_t* d_seq, int32_t val, void* stream);
void dsp2_wait_seq(int32_t* d_seq, const int32_t* d_target, void* stream);
void dsp2_commit_verify_dev(const float* head_mixed, const float* tap_dev, int n_taps,
                            int aux_slot0, int bnd34_slot, int bnd38_slot,
                            const int32_t* raw_sel_5, int64_t qsa_layer_stride, int64_t qsa_row_stride,
                            int k_sel, int w_loc, const int32_t* d_meta_commit4,
                            float* h_prev_out, float* aux_prev_out,
                            float* bnd34_out, float* bnd38_out, uint8_t* bnd_valid_out,
                            int32_t* out_slots_5, int32_t* out_cnts_5, void* stream);

}  // namespace strata::kernels
