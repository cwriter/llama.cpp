# Server prefetch strand (PLE page-cache readahead)

The Flash-Next PLE table (`per_layer_token_embd`, 26.8 GiB IQ4_NL) stays mmapped on the host.
Prefill gathers 16 rows per token from it, so a prompt whose rows are not in the page cache waits for
random 4 KiB reads.

## Where the cold cost is

Measured with temporary timing of the host time of each ubatch in `llama_context::decode` (not
committed), on a 3,847-token prompt at `-ub 1024`:

| | ub0 host | ub1 host | ub2 host | prompt |
|---|---|---|---|---|
| warm | ~114 ms | ~114 ms | ~112 ms | 1805 ms |
| cold | ~257 ms | ~258 ms | ~217 ms | 1950 ms |

The host runs far ahead of the GPU, which spends about 480 ms on each ubatch, so the faults of later
ubatches are hidden already. Only the first ubatch of a request is exposed, about 150 ms per cold
request. Gathering later ubatches early inside one decode call (lookahead depth 2) hid ub1 and ub2. But
it slowed ub0 by about 50 ms, because its reads competed for the same disk, and the request got slower.
That GPU-ring prototype is kept outside the tree as
`patches/ple-prefill-gpu-ring-codex-2026-11-24.patch`.

## Design

- `llama_prefetch_tokens(ctx, prefix, n_prefix, tokens, n_tokens)` hints that tokens will be decoded
  soon. For a model with a lazily loaded PLE table, one worker thread hashes the rows and issues
  `madvise(MADV_WILLNEED)` in consumption order, in slices of 512 tokens. The call is only a hint: no
  graph, input or tensor changes, so graph replay is unaffected.
- The server's prefetch strand (`tools/server/server-prefetch.h`) hands known upcoming token runs to
  registered consumers. Today the only consumer is the call above.
  - A task that has to wait gets its first `n_ubatch` uncached tokens hinted. A task waits when it
    arrives during a decode, or when no slot or the requested slot is free. The strand predicts the
    slot and the cached prefix with the slot scheduler's read-only `select()`.
  - In rolling mode, the next window of prompts that are being processed is hinted at each decode.
  - Each task is hinted at most once per token.

| variable | default | |
|---|---|---|
| `LLAMA_SERVER_PREFETCH_TOKENS` | `n_ubatch` | tokens hinted ahead per task, 0 disables the strand |
| `LLAMA_SERVER_PREFETCH_ROLLING` | 1 | also hint ahead of prompts being processed |

## Results (2026-11-24, production flags, 3 slots)

B is a cold 3,847-token prompt. The values are B's prompt time in ms for reps 0/1/2.

| | off | on | on + rolling |
|---|---|---|---|
| S1: idle server | 1987 / 3920 / 3855 | 1992 / 3856 / 3881 | 2022 / 3794 / 3721 |
| S2: B arrives while A decodes | 2897 / 3979 / 4031 | 2749 / 3883 / 3924 | 2638 (rep 0) |
| S3: B arrives during A's 16k prefill | 8692 / 8658 / 8574 | 8581 / 8510 / 8470 | 8305 (rep 0) |

- In S1 the strand never fires: an idle server launches the task at once, so there is no lead time.
- The rolling reps 1 and 2 were not fully evicted, so only rep 0 counts for that arm.
- Each cell is one run. The arms ran in a fixed order (off, on, rolling), and the pages left
  resident after eviction grew over the run, which favours the later arms. No off-vs-off spread was
  measured, so the 1 to 3% differences are not separated from noise. An interleaved rerun is still
  needed.
- A `mincore` check confirms the mechanism. Within 0.5 s of posting, all of a waiting task's
  first-ubatch pages are resident, and the rest of its pages are not. Without the strand they stay at
  about 4% until the task starts.
- Greedy outputs vary run to run in the third token with the strand off as well (QSA top-k).

## Interleaved rerun (rolling is now on by default)

The first A/B above ran the arms in a fixed order with leaky eviction. This rerun uses a prompt no earlier
request used for every measurement, so it is cold without relying on eviction. It alternates off, on and
rolling over 3 rounds. The values are the medians of B's prompt time against off. Off against off varies by
0.3 to 0.8% per cell.

| | S1 idle (rep 0 / rep 1) | S2 during decode | S3 during A's 16k prefill |
|---|---|---|---|
| on (waiting tasks only) | −0.3% / −0.2% | −2.5% / −1.0% | −0.9% / −0.7% |
| rolling | +1.7% / −1.4% | −4.1% / −1.9% | −2.5% / −2.3% |

A second run reproduced rolling at +1.6% / −1.4% (S1), −4.6% / −2.7% (S2) and −2.5% / −2.4% (S3). With rolling,
A's own 16k prefill is also about 1% faster, and its decode slightly faster.

The idle-server cost (about 30 ms on a cold 3.8k prompt) is not competition with the first ubatch's reads.
Holding the rolling hint back until that ubatch had issued its reads did not remove it (+1.2%), and it made S2
erratic, so that change was dropped.

## Three concurrent cold prompts (S4)

Three cold 3.8k prompts, one per slot, arrive 0.5 s apart. The table shows the time until all three finish,
median of 3 interleaved rounds against off:

| | rep 0 | rep 1 (re-plan state) |
|---|---|---|
| off | 6.49 s | 10.99 s |
| on (waiting tasks only) | +0.4% | −1.2% |
| rolling | **−2.8%** | **−3.5%** |

When all slots start at once nothing waits, so only the rolling lookahead has lead time.

## What the CPU split costs, per node

Nodes of the one CPU split in each graph, timed one at a time (the split runs synchronously on the submit
thread anyway):

| per graph | PLE gather + package send (`node_0#send`) | pool mask send | input embedding send |
|---|---|---|---|
| warm prefill | 2.1–2.7 ms | 0.8–1.9 ms | 0.3 ms |
| cold prefill, one request | 104–114 ms | 1.2–1.7 ms | 0.3 ms |
| cold, 3 concurrent | 74–82 ms | 1.0 ms | 0.3 ms |
| decode, one token | 0.01–0.06 ms | ~0 | |

The cold cost is page faults in the PLE gather, even with rolling on. `MADV_WILLNEED` only starts the reads. In a
burst of three cold prompts, the submit thread spends about 1.3 s of a 6.3 s burst faulting in PLE rows, and it
cannot submit other slots' work meanwhile. Warm and during decode, the split costs nothing measurable.

## Waiting for the lookahead reads, and covering the batch being submitted

Two more changes remove most of the remaining faults:
- **Populate.** For lookahead hints, the worker issues `MADV_WILLNEED` over a whole 512-token slice, so all the
  reads are in flight at once. Then `MADV_POPULATE_READ` waits for them and maps the pages into the process,
  so the gather on the submit thread no longer faults on them. On kernels before 5.14 it touches one byte per
  page instead. The gather's own rows keep plain `MADV_WILLNEED`: their gather starts right away.
- **Current batch.** The rolling window now starts at the first token the batch being submitted adds for each
  slot, not at the end of that batch. It ends `n_ahead` tokens past the batch. The later ubatches of a batch
  gather after the first one, so their rows get read while the first one runs.

Median of 3 interleaved rounds of B's time against off (S4: time until all three prompts finish):

| | S1 idle | S2 during decode | S3 during 16k prefill | S4 3 concurrent |
|---|---|---|---|---|
| rolling, `WILLNEED` only | +1.6% / −0.8% | −4.3% / −2.1% | −2.1% / −2.2% | −1.6% / +4.3% (erratic) |
| rolling + populate | +0.4% / −0.6% | −5.4% / −1.9% | −2.4% / −2.3% | −1.4% / −2.9% |
| **rolling + populate + current batch** (default) | **−1.4% / −5.2%** | **−5.3% / −5.6%** | **−3.2% / −2.9%** | **−3.6% / −11.2%** |

The first two rows are from one run and the last from another, each against its own off. The cold idle
request that rolling used to slow down by 1.6% now gains as well.

## The gather's own readahead is asynchronous

Each ubatch also hints its own rows right before the CPU gather. On the submit thread that cost
15.5 to 16.7 ms per 1024-token ubatch, even with every page resident: about 16k `madvise` calls of
about 1 us each. The rows now go to the prefetch worker ahead of any token hints. The prefetch worker
belongs to `llama_model`, so the graph input can reach it. A warm 3,847-token prompt (alternated
sync/async/sync/async, the same binary with a switch that was not committed):

| | sync | async | sync | async |
|---|---|---|---|---|
| alone (rep 1/2) | 3314 / 3315 | 3259 / 3262 | 3319 / 3320 | 3275 / 3260 |
| while another slot decodes (rep 1/2) | 3468 / 3502 | 3417 / 3433 | 3476 / 3480 | 3425 / 3459 |

That is about 50 ms per request, three ubatches of about 16 ms. While the host runs ahead of the GPU
(rep 0, before the re-plan issue below sets in), it was hidden anyway.

## Open

- Separately, in every arm, a 3.8k prompt that follows a 16k or a concurrent prompt re-plans every
  ubatch (about 5 graph reallocations per request) and takes about 3.9 s instead of 2.0 s. This is far
  larger than anything prefetch can win.
- The idle-server cost of rolling with `WILLNEED` only (+30 ms) is gone with populate + current batch. Its cause was
  never pinned down: a worker at `SCHED_IDLE` changed nothing, and holding the hint back changed nothing either.
