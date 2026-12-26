// Included after the native Qwen4 tensor and cache types in qwen4_runner.cpp.
// Keep Q4NX weights in their original byte layout. Only the tiny, randomly
// addressed PLE lookup stays on the host alongside the input embedding.
class Qwen4Gpu {
    using Buffer = DecodeCommands::Buffer;
    DecodeCommands cmd;
    Buffer residual{}, normed{}, low{}, gate{}, cur{}, result{}, logits{}, topk_vals{}, topk_ids{}, dummy{};
    Buffer qkv{}, z{}, conv{}, gated{}, ple_input{}, ple_history{}, position{};
    Buffer router{}, routes{}, expert_gate{}, expert_up{}, hidden{}, expert_down{}, shared_down{};
    Buffer scores{}, index_scores{}, selected{}, index_grid{};
    using Banks = std::array<Buffer, 2>;
    struct Experts { Banks gate, up, down; };
    std::array<Experts, kNumLayers> tables{};
    Buffer batch_input{}, batch_routes{}, batch_output{};
    static constexpr unsigned max_batch = 256;
    struct State {
        Buffer conv{}, ssm{}, k{}, v{}, idx_k{};
    };
    std::array<State, kNumLayers> state{};
    bool device_current = false;
    bool host_current = true;

    Buffer floats(size_t n) { return cmd.allocate(n * sizeof(float)); }
    Buffer weights(const std::vector<float> &v) { return cmd.allocate(v.size()*sizeof(float), v.data()); }

    // Split the vocabulary head so even its largest descriptor stays under 128 MiB.
    void q8(const uint8_t *w, uint32_t rb, uint32_t kc, Buffer input, Buffer output, uint32_t offset = 0) {
        while (rb) {
            uint32_t rows = std::min(rb, 1024u);
            size_t bytes = size_t(rows) * kc * kQ8nxChunkBytes;
            cmd.dispatch(rows <= 256 ? "qwen_gemv" : "q8nx_gemv", {cmd.allocate(bytes, w), input, output},
                         {0, rows, kc, 1, kc*256, rows*32, 0, offset}, rows);
            w += bytes;
            rb -= rows;
            offset += rows*32;
        }
    }

    void matvec(const std::vector<float> &w, Buffer output, uint32_t offset = 0) {
        cmd.dispatch("qwen_matvec", {weights(w), cur, output}, {kHidden, 0, 0, offset}, w.size()/kHidden);
    }

    void mix(const std::vector<float> &norm, const uint16_t *down, const uint16_t *up, bool final = false) {
        cmd.dispatch("qwen_mix", {normed, residual, weights(norm), low, routes}, {0}, 4);
        cmd.barrier();
        uint32_t rows = final ? kHcLowRank : kHcLowRank + kHcMult;
        cmd.dispatch("qwen_matvec", {cmd.allocate(rows*kHcDim*2, down), normed, low},
                     {kHcDim, 1, 1}, rows);
        cmd.barrier();
        cmd.dispatch("qwen_matvec", {cmd.allocate(kHcDim*kHcLowRank*2, up), low, gate},
                     {kHcLowRank, 1}, kHcDim);
        cmd.barrier();
        cmd.dispatch("qwen_mix", {cur, normed, gate, low, routes}, {1}, 8);
        cmd.barrier();
    }

    void ple(const LayerWeights &l) {
        q8(l.ple_key_ptr, 256, 8, ple_input, qkv);
        q8(l.ple_val_ptr, 64, 8, ple_input, z);
        cmd.barrier();
        cmd.dispatch("qwen_ple", {residual, qkv, z, weights(l.ple_norm_key), weights(l.ple_norm_query),
                                  weights(l.ple_norm_conv), weights(l.ple_conv1d_t), ple_history}, {}, 4);
        cmd.barrier();
    }

    void deltanet(const LayerWeights &l, State &s) {
        s.conv = floats(4*8192);
        s.ssm = floats(32*128*128);
        auto params = floats(256);
        auto *p = static_cast<float *>(params.mapped);
        std::copy_n(l.ssm_dt_bias.data(), 32, p+64);
        std::copy_n(l.ssm_a.data(), 32, p+96);
        std::copy_n(l.ssm_norm.data(), 128, p+128);
        q8(l.qkv_proj_ptr, 256, 8, cur, qkv);
        q8(l.gate_proj_ptr, 128, 8, cur, z);
        matvec(l.ssm_alpha_t, params);
        matvec(l.ssm_beta_t, params, 32);
        cmd.barrier();
        auto taps = weights(l.ssm_conv1d);
        cmd.dispatch("deltanet_conv_norm", {qkv, s.conv, taps, conv}, {0}, 64);
        cmd.barrier();
        cmd.dispatch("deltanet_conv_norm", {qkv, s.conv, taps, conv}, {1}, 32);
        cmd.barrier();
        cmd.dispatch("deltanet_recurrence", {conv, z, s.ssm, params, gated}, {}, 32);
        cmd.barrier();
        q8(l.ssm_out_full_ptr, 64, 16, gated, result);
    }

    void attention(const LayerWeights &l, State &s) {
        s.k = floats(capacity*512);
        s.v = floats(capacity*512);
        s.idx_k = floats(capacity*128);
        q8(l.q_proj_ptr, 256, 8, cur, qkv);
        q8(l.k_proj_ptr, 16, 8, cur, qkv, 8192);
        q8(l.v_proj_ptr, 16, 8, cur, qkv, 8704);
        matvec(l.idx_k_proj, qkv, 9216);
        matvec(l.idx_q_proj, qkv, 9344);
        cmd.barrier();
        std::vector<float> norms;
        for (auto *n : {&l.q_norm, &l.k_norm, &l.idx_k_norm, &l.idx_q_norm})
            norms.insert(norms.end(), n->begin(), n->end());
        cmd.dispatch("qwen_attention", {qkv, weights(norms), position, s.k, s.v, s.idx_k}, {}, 23);
        cmd.barrier();
        cmd.dispatch("qwen_index", {qkv, s.idx_k, position, index_scores}, {}, 0, 1, index_grid.handle);
        cmd.barrier();
        cmd.dispatch("qwen_select", {index_scores, position, selected}, {}, 1);
        cmd.barrier();
        cmd.dispatch("qwen_scores", {qkv, s.k, position, selected, scores}, {}, 128, 16);
        cmd.barrier();
        cmd.dispatch("qwen_context", {scores, position, s.v, selected, qkv, gated}, {0}, 1, 16);
        cmd.barrier();
        cmd.dispatch("qwen_context", {scores, position, s.v, selected, qkv, gated}, {1}, 16, 16);
        cmd.barrier();
        q8(l.o_proj_full_ptr, 64, 16, gated, result);
    }

    Banks banks(const uint8_t *w) {
        constexpr size_t half = (kNumExperts/2) * 16u * 8u * kQ4kChunkBytes;
        return {cmd.allocate(half, w), cmd.allocate(half, w+half)};
    }

    void experts(const Banks &bank, uint32_t kc, Buffer input, Buffer output, bool batch=false) {
        cmd.dispatch("qwen_experts", {bank[0], bank[1], input, batch ? batch_routes : routes, output},
                     {kc, unsigned(batch)}, 128/kc, kTopKExperts*(batch ? max_batch : 1));
    }

    void ffn(const LayerWeights &l, Experts &table) {
        table = {banks(l.gate_exps_ptr), banks(l.up_exps_ptr), banks(l.down_exps_ptr)};
        matvec(l.moe_router_t, router);
        matvec(l.shared_expert_gate, router, kNumExperts);
        // Append the shared expert to the eight routed experts for the SiLU pass.
        q8(l.share_gate_ptr, 16, 8, cur, expert_gate, 4096);
        q8(l.share_up_ptr, 16, 8, cur, expert_up, 4096);
        cmd.barrier();
        cmd.dispatch("qwen_route", {router, routes}, {}, 1);
        cmd.barrier();
        experts(table.gate, 8, cur, expert_gate);
        experts(table.up, 8, cur, expert_up);
        cmd.barrier();
        cmd.dispatch("qwen_mix", {hidden, expert_gate, expert_up, low, routes}, {3}, 18);
        cmd.barrier();
        experts(table.down, 2, hidden, expert_down);
        auto shared_input = hidden;
        shared_input.offset = 4096*sizeof(float);
        shared_input.bytes = 512*sizeof(float);
        cmd.dispatch("q8nx_gemv", {cmd.allocate(64*2*kQ8nxChunkBytes, l.share_down_ptr), shared_input, shared_down},
                     {0, 64, 2, 1, 512, 2048, 0, 0}, 64);
        cmd.barrier();
        cmd.dispatch("qwen_mix", {residual, expert_down, shared_down, low, routes}, {4}, 8);
        cmd.barrier();
    }

    void record_prompt_experts() {
        // Keep the batched NPU/CPU prompt path, but avoid touching all 17 GiB
        // of mmap-backed expert tables again on the CPU.
        batch_input = floats(max_batch*kHidden);
        batch_routes = floats(1+16*max_batch);
        batch_output = cmd.allocate(max_batch*kHidden*sizeof(float), nullptr, true);
        auto g = floats(max_batch*4096), u = floats(max_batch*4096);
        auto h = floats(max_batch*4096), down = floats(max_batch*8*kHidden);
        for (const auto &table : tables) {
            cmd.begin_batch();
            experts(table.gate, 8, batch_input, g, true);
            experts(table.up, 8, batch_input, u, true);
            cmd.barrier();
            cmd.dispatch("qwen_mix", {h, g, u, low, batch_routes}, {5}, 16, max_batch);
            cmd.barrier();
            experts(table.down, 2, h, down, true);
            cmd.barrier();
            cmd.dispatch("qwen_mix", {batch_output, down, u, low, batch_routes}, {6}, 8, max_batch);
            cmd.finish();
        }
    }

public:
    static constexpr uint64_t min_vram = 24ull << 30;
    uint32_t capacity = 0;
    explicit Qwen4Gpu(DecodeDevice device) : cmd(device) {}
    uint64_t bytes() const { return cmd.allocated_bytes; }
    unsigned dispatches(bool head) const { return head ? cmd.dispatches : cmd.body_dispatches; }

    void build(const std::array<LayerWeights, kNumLayers> &layers, const std::vector<float> &output_norm,
               const uint16_t *output_down, const uint16_t *output_up, const uint8_t *lm_head,
               uint32_t context) {
        // Reserve 21 GiB for the weights, recurrence, scratch and headroom.
        // Ten attention layers each cache K, V and index K in FP32.
        const uint64_t available = cmd.begin(HEARTH_VK_SHADER_PATH, min_vram);
        constexpr uint64_t per_token = 10ull*(512+512+128)*sizeof(float) + sizeof(float);
        capacity = std::min<uint64_t>({context, (available-(21ull<<30))/per_token,
                                       cmd.max_buffer_range/(512*sizeof(float)), 262144u});
        index_grid = cmd.allocate(sizeof(VkDispatchIndirectCommand), nullptr, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
        residual = floats(kHcDim);
        normed = floats(kHcDim);
        low = floats(kHcLowRank+kHcMult);
        gate = floats(kHcDim);
        cur = floats(kHidden);
        result = floats(kHidden);
        logits = floats(kVocabSize);
        topk_vals = cmd.allocate(256u * sizeof(float), nullptr, true);
        topk_ids = cmd.allocate(256u * sizeof(uint32_t), nullptr, true);
        dummy = floats(16);
        qkv = floats(9856);
        z = floats(4096);
        conv = floats(8192);
        gated = floats(4096);
        ple_input = floats(2048);
        ple_history = floats(10*8192);
        position = floats(65);
        router = floats(257);
        routes = floats(17);
        expert_gate = floats(9*512);
        expert_up = floats(9*512);
        hidden = floats(9*512);
        expert_down = floats(8*2048);
        shared_down = floats(2048);
        scores = floats(16*2048);
        index_scores = floats(capacity);
        selected = floats(2048);
        for (int i=0; i<kNumLayers; ++i) {
            const auto &l = layers[i];
            if (l.is_ple) ple(l);
            mix(l.hc_attn_norm, l.hc_attn_down_inject, l.hc_attn_up.data());
            if (l.is_full_attn) attention(l, state[i]);
            else deltanet(l, state[i]);
            cmd.barrier();
            cmd.dispatch("qwen_mix", {residual, result, cur, low, routes}, {2}, 32);
            cmd.barrier();
            mix(l.hc_ffn_norm, l.hc_ffn_down_inject, l.hc_ffn_up);
            ffn(l, tables[i]);
        }
        cmd.begin_head();
        mix(output_norm, output_down, output_up, true);
        q8(lm_head, 7760, 8, cur, logits);
        cmd.barrier();
        cmd.dispatch("dense_ops", {logits, topk_vals, topk_ids, dummy},
                     {5u, uint32_t(kVocabSize), 0u, 0u, 0u, 0u, 0u, 0u}, 256u);
        cmd.finish();
        record_prompt_experts();
    }

    void prompt_experts(int layer, unsigned count, const float *input,
                        const int *ids, const float *prob, float *output) {
        if (count > max_batch) throw std::runtime_error("Qwen4 GPU prompt batch too large");
        size_t bytes = count*kHidden*sizeof(float);
        std::memcpy(batch_input.mapped, input, bytes);
        auto *r = static_cast<float *>(batch_routes.mapped);
        *r++ = float(count);
        for (unsigned t=0; t<count; ++t) {
            for (int j=0; j<8; ++j) *r++ = float(*ids++);
            for (int j=0; j<8; ++j) *r++ = *prob++;
        }
        cmd.run_batch(layer);
        std::memcpy(output, batch_output.mapped, bytes);
    }

    // A restore replaces the device history. A save or batched prefill needs the
    // latest host history. Neither operation belongs in the per-token loop.
    void invalidate() { device_current = false; host_current = true; }

    void sync(bool to_host, size_t count, std::array<DeltaNetState, kNumLayers> &dn,
              std::array<KvCache, kNumLayers> &kv, std::vector<float> &history) {
        if (to_host ? host_current : device_current) return;
        if (count > capacity) throw std::runtime_error("Qwen4 GPU cache capacity exceeded");
        auto transfer = [to_host](Buffer b, void *ptr, size_t bytes) {
            if (!bytes) return;
            if (to_host) std::memcpy(ptr, b.mapped, bytes);
            else std::memcpy(b.mapped, ptr, bytes);
        };
        transfer(ple_history, history.data(), history.size()*sizeof(float));
        std::vector<float> transposed(32*128*128);
        for (int i=0; i<kNumLayers; ++i) {
            auto &s = state[i];
            if (s.k.handle) {
                auto &c = kv[i];
                if (to_host) {
                    c.k.resize(count);
                    c.v.resize(count);
                    c.idx_k.resize(count);
                }
                if (c.k.size()!=count || c.v.size()!=count || c.idx_k.size()!=count)
                    throw std::runtime_error("Qwen4 KV cache length mismatch");
                transfer(s.k, c.k.data(), count*sizeof(c.k[0]));
                transfer(s.v, c.v.data(), count*sizeof(c.v[0]));
                transfer(s.idx_k, c.idx_k.data(), count*sizeof(c.idx_k[0]));
            } else {
                auto &d = dn[i];
                transfer(s.conv, d.conv_state.data(), s.conv.bytes);
                if (to_host) std::memcpy(transposed.data(), s.ssm.mapped, s.ssm.bytes);
                float *src = to_host ? transposed.data() : d.ssm_state.data();
                float *dst = to_host ? d.ssm_state.data() : transposed.data();
                for (int h=0; h<32; ++h)
                    for (int j=0; j<128; ++j)
                        for (int k=0; k<128; ++k)
                            dst[h*16384+j*128+k] = src[h*16384+k*128+j];
                if (!to_host) std::memcpy(s.ssm.mapped, transposed.data(), s.ssm.bytes);
            }
        }
        device_current = host_current = true;
    }

    double step(const float *input, const PleSidecar &ple, const std::vector<int32_t> &tokens,
                int pos, float *out) {
        std::memcpy(residual.mapped, input, residual.bytes);
        if (ple.enabled()) ple.gather_2048(tokens, static_cast<float *>(ple_input.mapped));
        float table[65];
        table[0] = static_cast<float>(tokens.size()-1);
        for (int i=0; i<32; ++i) {
            float angle = pos * (1.0f/std::pow(kRopeTheta, float(i)/32.0f));
            table[1+i] = std::cos(angle);
            table[33+i] = std::sin(angle);
        }
        std::memcpy(position.mapped, table, sizeof(table));
        const uint32_t count = static_cast<uint32_t>(tokens.size());
        const VkDispatchIndirectCommand grid{count > 2048 ? (count+7)/8 : 1u, 1u, 1u};
        std::memcpy(index_grid.mapped, &grid, sizeof(grid));
        const auto start = std::chrono::steady_clock::now();
        cmd.run(out != nullptr);
        host_current = false;
        if (out) {
            std::fill_n(out, kVocabSize, -1e30f);
            const auto *tv = static_cast<const float *>(topk_vals.mapped);
            const auto *ti = static_cast<const uint32_t *>(topk_ids.mapped);
            for (int i = 0; i < 256; ++i) {
                if (ti[i] < uint32_t(kVocabSize)) out[ti[i]] = tv[i];
            }
        }
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
};
