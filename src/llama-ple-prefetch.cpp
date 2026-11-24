#include "llama-ple-prefetch.h"

#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdlib>

void llama_ple_hash_rows(const llama_hparams & hp, llama_token token, const llama_token * history, int32_t * rows) {
    // the windows grow one token at a time, so the XOR of the shorter one carries into the next
    // the EOS of the token itself does not cut its own context, as in the reference
    uint64_t mixed = uint64_t(token) * hp.ple_layer_multipliers[0];
    bool cut = false;
    for (uint32_t s = 1; s < hp.ple_ngram_size; ++s) {
        const llama_token t = history[hp.ple_ngram_size - 1 - s];
        cut = cut || t < 0 || t == (llama_token) hp.ple_eos_token_id;
        mixed ^= uint64_t(cut ? (llama_token) hp.ple_eos_token_id : t) * hp.ple_layer_multipliers[s];
        for (uint32_t g = 0; g < hp.ple_heads_per_ngram; ++g) {
            const uint32_t h = (s - 1) * hp.ple_heads_per_ngram + g;
            rows[h] = int32_t(mixed % hp.ple_head_vocab_sizes[h] + hp.ple_head_offsets[h]);
        }
    }
}

bool llama_ple_prefetcher::supported(const llama_model & model) {
    const auto * table = model.per_layer_tok_embd;
    return table && model.hparams.ple_n_heads > 0 && model.hparams.ple_ngram_size >= 2 &&
           model.can_prefetch.count(table) > 0;
}

llama_ple_prefetcher::llama_ple_prefetcher(const llama_model & model) : model(model) {
    worker = std::thread([this] { run(); });
}

llama_ple_prefetcher::~llama_ple_prefetcher() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stop = true;
        jobs.clear();
    }
    cv.notify_all();
    worker.join();
}

void llama_ple_prefetcher::hint(const llama_token * prefix, int32_t n_prefix, const llama_token * tokens, int32_t n_tokens) {
    if (n_tokens <= 0) {
        return;
    }
    const int32_t n_prev = (int32_t) model.hparams.ple_ngram_size - 1;

    job j;
    j.tokens.assign(n_prev, LLAMA_TOKEN_NULL);
    for (int32_t k = 0; k < std::min(n_prefix, n_prev); ++k) {
        // right-align: the last prefix token sits just before tokens[0]
        j.tokens[n_prev - 1 - k] = prefix[n_prefix - 1 - k];
    }
    j.tokens.insert(j.tokens.end(), tokens, tokens + n_tokens);
    {
        std::lock_guard<std::mutex> lock(mtx);
        jobs.push_back(std::move(j));
    }
    cv.notify_one();
}

void llama_ple_prefetcher::hint_rows(const int32_t * rows, size_t n_rows) {
    if (n_rows == 0) {
        return;
    }
    job j;
    j.rows.assign(rows, rows + n_rows);
    {
        std::lock_guard<std::mutex> lock(mtx);
        jobs.push_front(std::move(j));
    }
    cv.notify_one();
}

void llama_ple_prefetcher::run() {
    const auto & hp    = model.hparams;
    const auto * table = model.per_layer_tok_embd;

    const size_t n_prev  = hp.ple_ngram_size - 1;
    const size_t n_heads = hp.ple_n_heads;
    // one ubatch-sized slice per madvise batch, so earlier tokens are queued for I/O first
    // (llama_prefetch sorts each batch by address)
    const size_t chunk = 512;

    std::vector<int32_t> rows;
    while (true) {
        job j;
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait(lock, [this] { return stop || !jobs.empty(); });
            if (stop) {
                return;
            }
            j = std::move(jobs.front());
            jobs.pop_front();
        }

        if (j.tokens.empty()) {
            llama_prefetch_rows(table, j.rows.data(), j.rows.size());
            continue;
        }

        const size_t n  = j.tokens.size() - n_prev;
        const size_t i0 = j.done;
        const size_t i1 = std::min(n, i0 + chunk);
        rows.resize((i1 - i0) * n_heads);
        for (size_t i = i0; i < i1; ++i) {
            llama_token tok = j.tokens[n_prev + i];
            if (tok < 0) {
                // a non-text position (image); its row is not known here
                tok = (llama_token) hp.ple_eos_token_id;
            }
            llama_ple_hash_rows(hp, tok, j.tokens.data() + i, rows.data() + (i - i0) * n_heads);
        }
        // lookahead: wait here until the rows are read and mapped, so the gather on the submit thread does not
        // fault on them later (the gather's own rows, above, only get the readahead: it starts right away)
        llama_prefetch_rows(table, rows.data(), rows.size(), /*populate =*/ true);

        // the rest of this job goes back after any rows jobs, which a ubatch is waiting for
        j.done = i1;
        if (j.done < n) {
            std::lock_guard<std::mutex> lock(mtx);
            if (stop) {
                return;
            }
            auto it = jobs.begin();
            while (it != jobs.end() && it->tokens.empty()) {
                ++it;
            }
            jobs.insert(it, std::move(j));
        }
    }
}
