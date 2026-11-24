#pragma once

#include "llama.h"

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

struct llama_hparams;
struct llama_model;

// The 16 PLE table rows of one token. history holds the ple_ngram_size - 1 preceding tokens,
// oldest first; a negative entry (no predecessor) or an EOS cuts the window and reads as EOS.
void llama_ple_hash_rows(const llama_hparams & hp, llama_token token, const llama_token * history, int32_t * rows);

// Issues page-cache readahead for the PLE rows of tokens that are known to come, ahead of the
// ubatch that gathers them. Only a hint: the graph and its inputs do not change, and a wrong
// or late hint costs nothing but I/O. One worker thread works through the hints in order.
class llama_ple_prefetcher {
public:
    explicit llama_ple_prefetcher(const llama_model & model);
    ~llama_ple_prefetcher();

    // Can this model use it at all (a host-mapped PLE table that may be paged out)?
    static bool supported(const llama_model & model);

    // prefix: up to ple_ngram_size - 1 tokens just before tokens[0], oldest first
    void hint(const llama_token * prefix, int32_t n_prefix, const llama_token * tokens, int32_t n_tokens);

    // rows a ubatch is about to gather: served before the token hints, which are for later work.
    // Takes the madvise() syscalls (about 1 us per row, 16 ms for a 1024-token ubatch) off the caller.
    void hint_rows(const int32_t * rows, size_t n_rows);

private:
    struct job {
        std::vector<llama_token> tokens; // n_prev history tokens, then the hinted tokens
        std::vector<int32_t>     rows;   // or table rows, when tokens is empty
        size_t                   done = 0; // hinted tokens so far: a token job yields after each slice
    };

    void run();

    const llama_model & model;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<job> jobs;
    bool stop = false;

    std::thread worker;
};
