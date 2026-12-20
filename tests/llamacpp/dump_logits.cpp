// Dump llama.cpp logits for a fixed token sequence, optionally with one LoRA adapter applied.
//
// Usage: dump_logits <model.gguf> <out.f32> <adapter.gguf|-> <scale> <tok0> [tok1 ...]
//
// Writes n_tokens * n_vocab float32 logits (row-major, one row per input token) to <out.f32>.
// Runs on the CPU only, single-threaded, so the result is deterministic. Built by tests/test_llamacpp_adapter.py
// against the libllama of the llama.cpp checkout named by RUSKIN_LLAMA_CPP.
#include "ggml-backend.h"
#include "llama.h"

#include <map>
#include <regex>
#include <string>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Optional debugging aid: with DUMP_TENSORS_DIR and DUMP_TENSORS_RE set, every F32 graph node whose name matches the
// regex is written to <dir>/<name>.f32, with its ggml shape (ne0..ne3) in <dir>/<name>.shape.
struct dump_ctx {
    std::string dir;
    std::regex re;
    std::map<std::string, int> seen;  // a name used twice in one graph gets a #2, #3 ... suffix
};

static bool dump_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * d = (dump_ctx *) ud;
    const bool want = t->type == GGML_TYPE_F32 && std::regex_match(std::string(t->name), d->re);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        if (ggml_is_contiguous(t)) {
            ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        } else {
            size_t k = 0;
            for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
            for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
            for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                float v;
                ggml_backend_tensor_get(t, &v, i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], sizeof(float));
                buf[k++] = v;
            }
        }
        const int n = ++d->seen[t->name];
        std::string base = d->dir + "/" + t->name + (n > 1 ? "#" + std::to_string(n) : "");
        FILE * f = fopen((base + ".f32").c_str(), "wb");
        fwrite(buf.data(), sizeof(float), buf.size(), f);
        fclose(f);
        f = fopen((base + ".shape").c_str(), "w");
        fprintf(f, "%lld %lld %lld %lld\n", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
        fclose(f);
    }
    return true;
}

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <model.gguf> <out.f32> <adapter.gguf|-> <scale> <tok0> [tok1 ...]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * out_path = argv[2];
    const char * lora_path = argv[3];
    const float scale = strtof(argv[4], nullptr);
    std::vector<llama_token> tokens;
    for (int i = 5; i < argc; i++) {
        tokens.push_back((llama_token) atoi(argv[i]));
    }

    llama_log_set(quiet, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "failed to load model %s\n", model_path);
        return 3;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    // single-threaded by default (deterministic); DUMP_LOGITS_THREADS speeds up real-model smoke runs
    const char * threads_env = getenv("DUMP_LOGITS_THREADS");
    const int n_threads = threads_env ? atoi(threads_env) : 1;
    cp.n_threads = n_threads > 0 ? n_threads : 1;
    cp.n_threads_batch = cp.n_threads;
    cp.no_perf = true;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    dump_ctx dctx;
    const char * dump_dir = getenv("DUMP_TENSORS_DIR");
    const char * dump_re = getenv("DUMP_TENSORS_RE");
    if (dump_dir && dump_re) {
        dctx.dir = dump_dir;
        dctx.re = std::regex(dump_re);
        cp.cb_eval = dump_cb;
        cp.cb_eval_user_data = &dctx;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 4;
    }

    if (strcmp(lora_path, "-") != 0) {
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, lora_path);
        if (!adapter) {
            fprintf(stderr, "failed to load adapter %s\n", lora_path);
            return 5;
        }
        float s = scale;
        if (llama_set_adapters_lora(ctx, &adapter, 1, &s) != 0) {
            fprintf(stderr, "failed to apply adapter %s\n", lora_path);
            return 6;
        }
    }

    const int n = (int) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "llama_decode failed\n");
        return 7;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", out_path);
        return 8;
    }
    for (int i = 0; i < n; i++) {
        const float * row = llama_get_logits_ith(ctx, i);
        if (!row || fwrite(row, sizeof(float), n_vocab, f) != (size_t) n_vocab) {
            fprintf(stderr, "failed to read/write logits row %d\n", i);
            return 9;
        }
    }
    fclose(f);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
