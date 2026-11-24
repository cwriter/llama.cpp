#pragma once

#include "llama.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <vector>

// Prefetch strand of the slot scheduler: it looks at work that is known but not decoded yet, and
// hands the token runs that will be decoded next to every registered consumer, so they can start
// slow preparation (page-cache reads, cache fills, ...) while the GPU still runs earlier work.
//
// A hint is never required for correctness: consumers must not change anything that a decode
// depends on. A token is hinted at most once per task, in the order the strand reaches it.
struct server_prefetch_item {
    int id_task = -1;
    int id_slot = -1;            // the slot the task runs or is expected to run on, -1 if unknown

    llama_pos pos = 0;           // position of tokens[0] in the task's prompt
    const llama_token * prefix = nullptr; // the tokens just before tokens[0], oldest first
    int32_t n_prefix = 0;
    const llama_token * tokens = nullptr;
    int32_t n_tokens = 0;
};

struct server_prefetch {
    using consumer = std::function<void(const server_prefetch_item &)>;

    // tokens hinted ahead per task, 0 disables the strand
    int32_t n_ahead = 0;

    // also hint the next tokens of prompts that are being processed, at the start of each decode:
    // -2.5..-4.6% for a prompt that arrives while another slot works, about +30 ms on a cold prompt to an idle server
    bool rolling = true;

    void init_from_env(int32_t n_ahead_default) {
        n_ahead = n_ahead_default;
        if (const char * v = std::getenv("LLAMA_SERVER_PREFETCH_TOKENS")) {
            n_ahead = std::max(0, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_SERVER_PREFETCH_ROLLING")) {
            rolling = std::atoi(v) != 0;
        }

    }

    void add_consumer(consumer c) {
        consumers.push_back(std::move(c));
    }

    bool enabled() const {
        return n_ahead > 0 && !consumers.empty();
    }

    // Keep the next n_ahead tokens of a task's prompt hinted, counting from pos (the first token
    // not decoded yet). tokens: the whole prompt, LLAMA_TOKEN_NULL at non-text positions; a run
    // stops at the first one. Only what was not hinted before is handed on. Thread-safe.
    // Returns the number of tokens hinted by this call.
    // end: hint up to here instead of n_ahead past pos (0: pos + n_ahead)
    int32_t hint(int id_task, int id_slot, const std::vector<llama_token> & tokens, size_t pos, size_t end_req = 0) {
        if (!enabled() || pos >= tokens.size()) {
            return 0;
        }

        const size_t end = std::min(tokens.size(), end_req ? end_req : pos + (size_t) n_ahead);
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (hinted_end.size() > 4096) {
                hinted_end.clear(); // only a dedupe aid
            }
            size_t & done = hinted_end[id_task];
            pos = std::max(pos, done);
            if (pos >= end) {
                return 0;
            }
            done = end;
        }

        size_t n = 0;
        while (pos + n < end && tokens[pos + n] != LLAMA_TOKEN_NULL) {
            ++n;
        }
        if (n == 0) {
            return 0;
        }

        size_t p0 = pos;
        while (pos - p0 < 8 && p0 > 0 && tokens[p0 - 1] != LLAMA_TOKEN_NULL) {
            --p0;
        }

        server_prefetch_item item;
        item.id_task  = id_task;
        item.id_slot  = id_slot;
        item.pos      = (llama_pos) pos;
        item.prefix   = tokens.data() + p0;
        item.n_prefix = (int32_t) (pos - p0);
        item.tokens   = tokens.data() + pos;
        item.n_tokens = (int32_t) n;
        for (const auto & c : consumers) {
            c(item);
        }
        return item.n_tokens;
    }

    void forget(int id_task) {
        std::lock_guard<std::mutex> lock(mtx);
        hinted_end.erase(id_task);
    }

private:
    std::vector<consumer> consumers;

    std::mutex mtx;
    std::unordered_map<int, size_t> hinted_end; // per task: the prompt is hinted up to here
};
