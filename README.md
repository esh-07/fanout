# fanout

A small LLM inference engine (paged KV cache, continuous batching, chunked prefill, copy-on-write group fork), written to measure what each of those buys for GRPO-style rollouts, where every prompt is sampled G times. On 32 prompts × 8 completions with long-tailed output lengths and a 4 GiB KV budget (32k token slots), the full stack prefills each prompt once instead of eight times and finishes in 517 steps where static batching, given the same memory, takes 3,397. Replayed through a roofline model of an 8B model on an H100, that is 6.7× the throughput of static batching and 1.4× that of paged attention alone (1.33× and 1.39× on two other draws of the same workload shape). Those gaps depend heavily on memory pressure, which a workload this small only creates because the pool is small. The memory sweep below measures the same gaps on a different draw, where they are 7.1× and 1.39× at 32k slots. With the roughly 50 GB of KV a real H100 has room for next to this model's weights (a 400k-slot pool), they shrink there to 2.2× over static batching and 1.28× over paged attention, and what's left is padding and finished rows on one side and prefill on the other.

![main results](figures/main.png)

## The question

A GRPO step takes a batch of prompts, samples G completions for each, scores them, and normalizes rewards within each group. Generation is usually most of the step's wall-clock time. The simplest way to produce the rollouts is a batched `generate()`: repeat each prompt G times, pad, preallocate a KV cache of `prompt + max_tokens` per row, and decode until every row is done. That is wasteful in three separate ways:

1. A batch runs until its longest completion finishes, so with long-tailed lengths most rows sit finished while still being computed.
2. Each row reserves KV for the worst case. If the median completion is 96 tokens and the cap is 512, most of that memory is never written, and it caps how many sequences fit.
3. The same prompt is prefilled G times and stored G times.

Continuous batching fixes the first, paged KV the second, prefix sharing the third. They interact: the third frees memory, which matters only if the second lets you use it. This repo isolates each one on the same workload, with the same model, the same memory budget and the same sampled tokens, to see how much each is worth and where each stops mattering.

## How it works

Everything is in `fanout/`: plain PyTorch, no custom kernels, about 1,200 lines.

### One operation for prefill, decode and recompute

A `Sequence` holds its tokens (prompt plus whatever it has sampled) and `num_computed`, the number of tokens whose K/V are already in the cache. A step runs `tokens[num_computed : num_computed + n]` through the model for every scheduled sequence. A decode is the case `n == 1`. A chunked prefill is `n < len - num_computed`. A sequence resumed after preemption has `num_computed = 0` and simply prefills its prompt and its own earlier output again. There are no separate code paths for these, which is most of why the scheduler stays small.

All scheduled tokens are flattened into one `[T, d]` batch for the dense layers. Attention is split: decode queries are sorted by context length and cut into a few length buckets (padding a long-tailed batch to its single longest context gathers a lot of padding), and each prefill chunk gets its own SDPA call with an offset causal mask.

### Block tables

The cache is one tensor per K and V of shape `[layer, block, slot, head, head_dim]`, with 16 slots per block. A sequence owns a list of block ids; position `p` lives in block `table[p // 16]`, slot `p % 16`. Blocks are handed out on demand by a ref-counted allocator, so a sequence holds at most 15 unused slots no matter how long it might eventually get.

```
prompt "def parse(..." (37 tokens), forked into G=3 completions

                  block 4        block 9        block 2 (partial: 5/16)
parent table:   [ 0 ........15][16 .......31][32..36 ...........]
                   ref=3          ref=3          ref=3

after each child's first decode step:
child 0:        [ 4 ][ 9 ][ 11 ]   <- copy of block 2, then slot 5 written
child 1:        [ 4 ][ 9 ][ 14 ]   <- copy of block 2
child 2:        [ 4 ][ 9 ][  2 ]   <- last one out owns the original, no copy
```

### Group fork

With `fork=True`, a request with `n` seeds enters the queue as a single parent sequence that reserves `n` seats. When its prefill finishes, the engine builds `n` children that copy the parent's block table and increment every ref count, and each child samples its first token from the parent's last-position logits using its own RNG. The parent is dropped. The prompt's full blocks are now shared and never written again. The last, partial block is shared too, until a child needs to append into it. At that point the scheduler sees `ref_count > 1`, allocates a fresh block, schedules a copy (applied before the forward pass), and moves the child onto the copy. The last child left on the original writes in place.

Preempting a forked child drops only its own references. When it resumes it no longer shares anything (unless the prefix cache can find the blocks again), which is the price of preempting single sequences rather than whole groups.

### Scheduler

The policy is close to vLLM's: running sequences are served first, oldest first, one token per decode plus as much of an in-progress chunked prefill as the step's token budget allows (1024 tokens). If a sequence needs a block and there is none, the newest running sequence is preempted by recompute. Waiting sequences are admitted FCFS only in steps that preempted nothing, and only while there are free blocks for the chunk being admitted plus a 1% watermark plus, for a group parent, one block per child it is about to become.

`reserve_full=True` turns the same engine into the "contiguous" baseline: at admission a sequence must reserve `prompt + max_tokens` slots up front, as it would with one contiguous KV region per sequence. It never preempts and never runs out mid-sequence, and it can fit far fewer sequences. The compute path is identical to the paged engine, so any difference between the two is scheduling and memory, not kernels.

### Prefix cache

Full blocks can be registered under a hash of `(previous block's hash, this block's tokens)`. A block whose ref count drops to zero stays findable in an LRU until its slot is needed. At admission, a sequence walks its own block hashes, takes over every leading hit, and starts computing after them. It always leaves at least one token to compute, because it needs logits to sample from.

The interesting detail is when to publish a hash. If a block is registered after the forward pass that fills it, which is the obvious choice, siblings admitted in the same step cannot see it. In this GRPO batch that is about half of them. Publishing at allocation (`cache_on_allocate=True`) is safe here because each layer writes the step's new K/V before any attention in that layer reads the cache.

### Sampling

Temperature and top-p are applied row-wise in float64, and each sampled token consumes exactly one uniform from the sequence's own `torch.Generator` (inverse-CDF, not `torch.multinomial`). So the sampler itself adds no dependence on what else shares the batch, on preemption, or on which engine ran the sequence: the same logits always give the same token. The logits can still move by rounding error when the batch shape changes. In float64 that is far too small to flip a token, so every engine can be compared token for token. In float32 a sample that sits right on a CDF boundary can flip (see Correctness).

## Correctness

An inference engine that is fast and slightly wrong quietly makes RL off-policy: if a rollout's tokens or logprobs depend on what else was in the batch, the sampler is no longer drawing from the policy the trainer scores, and the update is biased unless something corrects for it, such as importance weights. So the tests ask for exact agreement.

- Every engine configuration is compared with `reference.py`, which reruns the full model over the whole sequence for every token. The configurations are paged with block sizes 1, 4 and 16, memory tight enough to force preemption, fork, fork under preemption, the prefix cache with both publish timings, fork with the prefix cache under preemption (both timings), contiguous reservation, no length buckets, and static batching. The model is float64, and the requirement is identical tokens plus logits within 1e-10 at every sampled position. Greedy and sampled requests are mixed, prompts run from 1 to 40 tokens, and stop lengths vary.
- In float32, the logits at every position of the engine's own output are compared with a full forward pass over that output (teacher forcing), to within 2e-5 absolute plus 1e-4 relative. Exact token equality is not demanded in float32: a different batch shape changes reduction order, and that can legitimately flip a sample that sits on a CDF boundary.
- A completion's tokens are the same whether it runs alone or among random other requests, with and without fork.
- An allocator property test runs 5,000 random allocate/incref/decref/register operations against a shadow model. After every engine run, every ref count is back to zero and the free, evictable and in-use sets partition the pool.
- With `check_writes=True` the engine asserts, on every step, that no slot of a block another sequence can see is ever overwritten. Turning copy-on-write off trips this check on the first forked request.

```
python3 -m pytest -q        # 41 tests, about 7 s
```

## Results

### Setup

- Model: a 3.2M-parameter byte-level GPT (4 layers, d=256, 4 heads, RoPE), trained for 12 minutes on one CPU thread on CPython's stdlib source. Held-out loss is 1.17 nats/byte. It writes plausible-looking Python and nothing more.
- Workload: 32 prompts, each a random 64–256 byte window of held-out stdlib files, × 8 completions at temperature 1.0. Output lengths are drawn from a lognormal with median 96 and σ = 0.9, rounded and clipped to [4, 512]. This draw has median 94, mean 140 and p90 328; 2.7% hit the cap, and 7 of the 32 groups contain one. Lengths are enforced as stops, the way vLLM's own benchmarks use `ignore_eos`, so cost does not depend on the weights.
- Memory: every engine gets the same 32,768 KV token slots. Static batching gets as many rows as fit at `longest prompt + 512` (40 rows, 5 groups per batch). The contiguous engine reserves `prompt + 512` per sequence at admission. Up to 256 running sequences, a 1,024-token step budget, and 16-slot blocks.
- Two kinds of numbers. Measured: tokens/s of this repo on one CPU thread. Modeled: the exact sequence of steps each engine executed, replayed through `fanout/costmodel.py`, a roofline for an 8B dense model with GQA (128 KiB of KV per token, so the pool is 4 GiB) on an H100 at 60% of peak FLOP/s and 80% of peak HBM bandwidth. A 4 GiB pool is less than a tenth of the roughly 50 GB an 80 GB H100 would have left for KV next to the 8B model's 16 GB of weights. With outputs this short, a pool that small is what produces the memory pressure that real GRPO batches, with thousands of rollouts and much longer outputs, run into (see "Memory" for what changes as the pool grows). Everything else (steps, tokens computed, KV held) is an exact, deterministic count.

All six engines produced the same 256 completions, token for token, even in float32.

<!-- BEGIN:main -->
| engine | modeled tok/s, 8B on H100 | measured tok/s, CPU | mean running | peak KV held / live | prompt tokens computed | computed per generated | preemptions |
|:---|---:|---:|---:|---:|---:|---:|---:|
| static batching | 1,448 (1.00x) | 403 (1.00x) | 10 | 30.5k / 13.0k | 42.3k + 17.1k padding | 5.10 | 0 |
| continuous, contiguous KV | 4,698 (3.24x) | 1,086 (2.69x) | 31 | 32.4k / 13.8k | 42.3k | 2.17 | 0 |
| continuous, paged KV | 6,698 (4.63x) | 1,066 (2.65x) | 54 | 32.7k / 31.5k | 43.9k | 2.22 | 9 |
| paged + prefix cache | 8,367 (5.78x) | 1,080 (2.68x) | 66 | 31.2k / 29.3k | 24.5k | 1.68 | 0 |
| paged + prefix cache, eager publish | 9,510 (6.57x) | 1,262 (3.13x) | 69 | 19.2k / 18.3k | 7.0k | 1.19 | 0 |
| paged + group fork | 9,643 (6.66x) | 1,264 (3.14x) | 69 | 19.2k / 18.4k | 5.3k | 1.14 | 0 |
<!-- END:main -->

"Mean running" is sequences still generating per step; static batching computes every row of its batch (40 rows, or 16 in the last batch, which holds the two leftover groups) whether it is done or not. "Peak KV held / live" is slots allocated or reserved at the peak, and how many of those hold a real token. "Prompt tokens computed" counts real prompt tokens, including any recomputed after preemption. Static batching also runs left padding through the model; that is shown separately, and it counts toward its computed per generated.

Reading down the table, one fix at a time:

**Static to continuous batching.** 57% of the token-steps static batching computes are padding or rows that have already finished (104,859 of 182,688). On an average decode step, 10.5 of the 36.4 rows it computes are still generating. Letting finished sequences leave and new ones join cuts the number of steps by 3× and, in the cost model, triples throughput: decode at these batch sizes is bound by reading the weights, so step count is what matters.

**Contiguous to paged KV.** At its peak the contiguous engine holds 32.4k slots for 13.8k real tokens, so 58% of its memory holds no token yet. The sequences running at that point fill another 4.9k slots before they finish; the remaining 13.8k (42%) are reserved for tokens that will never be generated, because each reservation assumes 512 output tokens and most completions stop far short of that. The paged engine holds 32.7k slots for 31.5k real tokens (96% live; the rest is partially filled last blocks). That runs 1.7× more sequences per step and takes 42% fewer steps, even though it ran out of blocks nine times and had to recompute 1.7k tokens. Recompute is cheap next to the concurrency it buys.

**Paged to group fork.** Prompt compute drops from 43.9k tokens to 5.3k: exactly one prefill per prompt. Peak KV drops to 19.2k slots, so memory stops being the constraint at all. The run takes 517 steps, and the longest completion in the batch is 512 tokens. That is close to the floor. For this batch, nothing an engine does about memory can help any further (see "the floor" below). There were 210 copy-on-write copies: 7 per group, minus the two groups whose prompt length is an exact multiple of 16, which have no partial block to copy.

**Prefix caching instead of fork.** Fanning a group out as 8 independent requests and relying on a content-hash prefix cache recovers only 48% of the redundant prefill when block hashes are published after the forward pass that computes them. About half of the siblings are admitted in the same step as the first, before those hashes exist. Publishing at allocation time recovers 95%. The remaining gap to fork (1.7k tokens) is the prompt's last block, which each sibling recomputes: the partial block, or a whole one for the two prompts whose length is a multiple of 16, since a lookup always leaves at least one token to compute.

![timeline](figures/timeline.png)

The timeline shows the same thing over steps (log scale). Static batching repeatedly sags to a handful of live rows while a batch waits for its slowest member. The contiguous engine hits its reservation limit by step 6 and stays there until about step 630. The paged engine climbs to the same ceiling by step 30 and holds it until about step 160. The figure plots slots held, not filled, so the two plateaus look alike; at the peak, though, 42% of the contiguous engine's slots hold a real token, against 96% for paged. The fork engine peaks at 19.2k slots, 59% of the pool, and never runs short.

### Where the step time goes on CPU

<!-- BEGIN:gather -->
| bucket slack | KV blocks gathered (per layer) | relative | measured tok/s, CPU |
|:---|---:|---:|---:|
| none (pad to longest) | 0.89M | 1.00 | 940 |
| 1.3 | 0.79M | 0.89 | 1,161 |
| 1.1 | 0.70M | 0.78 | 1,211 |
<!-- END:gather -->

There is no paged-attention kernel here: each step gathers every decode sequence's blocks into a workspace and hands that to SDPA, so each KV byte is read, written, and read again. A GPU kernel reads blocks in place. Sorting decodes by context length and padding only within buckets of similar length cuts the blocks gathered by 11% at the default slack of 1.3, and by 22% at 1.1. In the committed run (`results/gather.json`), slack 1.1 is 4.3% faster than 1.3; an earlier full run gave 9.6%. Two runs of identical work at slack 1.3 (the main table's paged run and the gather run at 1.3, both 663 steps and 793,783 gathered blocks) differ by 9% in this run, so on this machine the difference is within noise. It was slower on the small workload I first tuned on, which is why the default is still 1.3. Either way the padding is not the main cost; the copy is. On this machine (`scripts/profile_step.py`, paged engine mid-run), the gather takes 43% of step time, SDPA 29%, and the dense layers 13%.

### Group size

256 completions per run, split as 256 prompts × 1 up to 16 prompts × 16. Each G draws its own prompts and output lengths (seed 1, not the main table's workload), so the rows differ a little in length (29.8k to 30.6k generated tokens), and the G=8 row does not reproduce the main table: fork gains 1.33× over plain paging here and 1.44× there. In the arrow columns each cell reads plain paged → paged + fork, and prompt tokens include recompute after preemption; the speedup columns are paged + fork over plain paged.

<!-- BEGIN:group_sweep -->
| G | prompt tokens per completion | peak KV held | mean running | modeled speedup | CPU speedup |
|:---|---:|---:|---:|---:|---:|
| 1 | 162 → 162 | 32.5k → 32.5k | 49 → 49 | 1.00x | 1.05x |
| 2 | 165 → 82 | 32.7k → 32.0k | 50 → 56 | 1.19x | 1.04x |
| 4 | 159 → 39 | 32.6k → 22.8k | 48 → 57 | 1.33x | 1.11x |
| 8 | 161 → 20 | 32.7k → 18.3k | 50 → 57 | 1.33x | 1.18x |
| 16 | 168 → 10 | 32.7k → 16.3k | 50 → 58 | 1.38x | 1.38x |
<!-- END:group_sweep -->

![group sweep](figures/group_sweep.png)

Prompt compute per completion falls as 1/G, as it should. Throughput doesn't keep up. The modeled gain from forking is 1.19× at G=2 and 1.33× at G=4, and then it changes little (1.33× at G=8, 1.38× at G=16). Differences that small are within what the workload draw alone moves: the same 32 × 8 setup gives 1.44× on the main table's draw, 1.33× here and 1.39× on the memory sweep's. From G=4 on, the fork engine is no longer short of memory (22.8k of 32.8k slots at peak), and its step count is within 2% of the 512-token longest completion. What's left to save is prefill, and that has diminishing returns: going from G=1 to G=2 removes half of all prompt compute, while going from G=8 to G=16 removes one sixteenth. On CPU the gain mostly keeps growing with G (last column, 1.04× at G=2 to 1.38× at G=16), because there prefill is a larger share of the cost and extra concurrency is worth less.

### Memory

Same shape of workload as the main table (32 prompts × 8, the same prompt- and output-length distributions), but a different draw (seed 2: 33.4k generated and 5.0k prompt tokens, against 35.8k and 5.3k), so the 32k row is close to the main table but not identical. KV pool from 8k to 400k token slots. Each cell is modeled tokens/s, then (mean running sequences, preemptions).

<!-- BEGIN:memory_sweep -->
| KV pool | static | contiguous | paged | paged + fork | fork + prefix cache |
|:---|---:|---:|---:|---:|---:|
| 8k | 480 (3, 0) | 1,692 (10, 0) | 3,374 (22, 87) | 4,017 (27, 176) | 4,948 (32, 229) |
| 16k | 725 (5, 0) | 2,967 (19, 0) | 5,009 (35, 37) | 7,155 (49, 29) | 7,476 (51, 36) |
| 32k | 1,288 (9, 0) | 4,646 (31, 0) | 6,585 (52, 9) | 9,153 (64, 0) | 9,153 (64, 0) |
| 64k | 1,963 (16, 0) | 6,147 (45, 0) | 7,130 (60, 0) | 9,153 (64, 0) | 9,153 (64, 0) |
| 400k | 4,130 (65, 0) | 7,130 (60, 0) | 7,130 (60, 0) | 9,153 (64, 0) | 9,153 (64, 0) |
<!-- END:memory_sweep -->

![memory sweep](figures/memory_sweep.png)

Paging's lead over up-front reservation is purely a memory effect, so it shrinks as memory gets cheaper: 2.0× at 8k slots, 1.7× at 16k, 1.4× at 32k, 1.16× at 64k. At 64k the paged engine no longer fills the pool (44.8k slots at peak), and the remaining gap is the contiguous engine still being capped by its reservations. Fork reaches the floor at 32k and gains nothing beyond it.

At 8k fork still beats plain paging (4,017 against 3,374 tok/s), but it preempted 176 times, and its prompt compute jumped from 5.0k (one prefill per prompt on this draw) to 31.6k tokens. A preempted child gives up its share of the prompt and comes back as a full-price sequence, so under heavy memory pressure fork degrades toward plain paging. Adding the eager prefix cache lets a resumed child find its group's prompt blocks again, as long as they haven't been evicted. At 8k slots that cuts prompt compute from 31.6k to 10.3k tokens and raises modeled throughput by 23%, even though it preempts more often (229 times), because each preemption is now cheap. With enough memory the two are identical.

The 400k row is about the 50 GB of KV an 80 GB H100 would actually have for this model. There every sequence's full reservation fits at once (256 × 768 is 197k slots), so the contiguous engine runs exactly the paged engine's schedule, and static batching runs all 256 rows as a single batch. What still separates the engines at that size is not memory: static batching computes padding and finished rows, and fork saves prefill. Fork is 2.2× static batching there and 1.28× plain paging, against 7.1× and 1.39× at 32k on this draw.

### Output-length spread

Static batching loses to continuous batching in two separate ways: every row reserves worst-case memory, and every batch waits for its slowest row. Holding the median output length at 96 and varying the lognormal spread pulls the two apart. 16 prompts × 8. The main table's workload has σ = 0.9, between the last two rows.

<!-- BEGIN:dispersion -->
| sigma | static: share of compute on padding or finished rows | contiguous vs static (modeled) | paged vs static (modeled) | paged vs static (CPU) |
|:---|---:|---:|---:|---:|
| 0.0 | 22% | 1.40x | 2.65x | 1.20x |
| 0.4 | 48% | 2.60x | 2.72x | 2.16x |
| 0.8 | 59% | 2.79x | 3.38x | 1.76x |
| 1.2 | 58% | 2.90x | 3.74x | 2.87x |
<!-- END:dispersion -->

![dispersion](figures/dispersion.png)

With no spread at all, every completion is 96 tokens. Continuous batching with up-front reservation still beats static batching by 1.4×. Nothing waits, so that gap is prompt padding plus batch granularity: 128 rows in batches of 40 leave a last batch of 8. The waiting cost then grows with the spread: 2.6× at σ=0.4 and 2.9× at σ=1.2, where more than half of what static batching computes is padding or finished rows.

Paging's share moves the other way. At σ=0 it is worth 1.9× on top of continuous batching, because a 96-token completion uses less than a fifth of the 512 tokens reserved for it. At σ=0.4 it is worth almost nothing (1.04×): the paged run takes exactly as many steps as the longest completion has tokens (363), so the floor binds before memory does. The paged engine's absolute modeled throughput (not in the table) falls with spread for the same reason, from 10.4k tok/s at σ=0 to 5.1k at σ=0.4 and 4.6k at σ=0.8: a 128-completion batch can't finish faster than its longest member, and the longest member grows from 96 to 363 to 512 tokens. At σ=1.2 it climbs back to 5.5k, and static and contiguous rise too. The longest completion had already hit the 512-token cap at σ=0.8 (at σ=1.2, 13 completions are clipped to it), so the step count barely moves (526 to 530) while the batch generates 24% more tokens.

The σ=0 row is also the clearest example of a gain that doesn't show up on CPU. Modeled, paged is 2.65× static. Measured on one core, most of that disappears: 0.97× in one full run and 1.20× in the committed one. Its advantage is running 108 sequences per step instead of 32, and on a single CPU core that buys little.

### Groups arriving online

32 groups of 8 arrive as a Poisson process, at 50% and 90% of the fork engine's offline capacity. Time here is the cost model's clock: every engine executes every step for real, but timestamps advance by the modeled cost of the step, so the latencies are deterministic and describe the 8B/H100 setting rather than a busy CPU. "Group done" is the time from arrival to the last of a group's 8 completions, which is when GRPO can compute that group's advantages.

<!-- BEGIN:poisson -->
| load | engine | first token p50 | group done p50 | group done p90 |
|:---|---:|---:|---:|---:|
| 50% | static batching | 6106 ms | 8.04 s | 14.84 s |
| 50% | continuous, contiguous KV | 31 ms | 2.52 s | 3.61 s |
| 50% | continuous, paged KV | 31 ms | 2.54 s | 3.61 s |
| 50% | paged + group fork | 10 ms | 2.25 s | 3.26 s |
| 90% | static batching | 8218 ms | 10.77 s | 18.30 s |
| 90% | continuous, contiguous KV | 142 ms | 2.79 s | 3.88 s |
| 90% | continuous, paged KV | 32 ms | 2.79 s | 4.12 s |
| 90% | paged + group fork | 10 ms | 2.33 s | 3.40 s |
| any | longest completion of each group, run alone |  | 2.14 s | 3.07 s |
<!-- END:poisson -->

![poisson](figures/poisson.png)

Static batching can't keep up at either rate. With the 4 GiB pool, its capacity on this workload is about a seventh of the fork engine's, so arrivals queue behind whole batches, and the median group waits seconds just for its first token. For the continuous engines, median first-token latency is about 30 ms (142 ms for contiguous reservation at 90% load), and fork cuts it to 10 ms because one prefill serves all eight samples.

The group-completion numbers are more sobering. If every group's longest completion ran entirely alone, with nothing else on the GPU, those stragglers alone would take 2.14 s at the median and 3.07 s at p90 (last row of the table). At 50% load the fork engine's group latencies are 2.25 s and 3.26 s, 5% and 6% above that. At 90% load they are 2.33 s and 3.40 s, 9% and 11% above. For group-normalized RL the serving engine has almost nothing left to give here. The rest is the length distribution.

One result went the other way. At 90% load, paged KV has a *worse* p90 group latency than contiguous reservation (4.12 s against 3.88 s), despite a much lower time to first token. Paging admits each arriving group as soon as it comes, all eight prompts at once, so the stragglers that are already running share steps with prefill chunks of up to 1024 tokens. A step like that is compute-bound, about 28 ms in the cost model against about 6 ms for a step of decodes alone, and most of the stragglers' extra time comes from those steps rather than from reading more KV. Contiguous reservation admits sequences a few at a time as reservations free up, so its slowest groups are late arrivals that wait about 0.8 s for their first token. Admitting more work trades the latency of what is running for the latency of what is waiting.

## What transfers to a GPU, and what doesn't

Transfers: everything that is a property of the scheduler and allocator rather than of the hardware. That covers how many steps a batch takes, how many tokens each engine pushes through the model, how much KV it holds and how much of that is live, how often it preempts, and how many sequences share a step. These are exact counts and they would be identical on any machine.

Doesn't: absolute tokens/s, and to a lesser degree the CPU speedups. On one CPU core the dense layers stop getting faster per token beyond a batch of about 16 (`scripts/profile_step.py` prints the curve), and the KV gather plus attention take most of a step. So on CPU, extra concurrency buys little and saved prefill buys a lot. On a GPU, decode at these batch sizes is limited by reading 16 GB of weights per step (about 6 ms on an H100), so running 2× the sequences per step is close to 2× the throughput. That is why the modeled gaps are larger than the measured ones, and why the modeled column is the one to read.

The cost model leaves out per-step scheduling and launch overhead, attention-kernel inefficiency at short contexts, sampling, and multi-GPU communication. Most of those cost a roughly fixed amount per step. Adding such a cost pulls each ratio toward the ratio of step counts, which for the headline fork ratios is below the modeled ratio, so they shrink. At 1 ms per step, fork over static goes from 6.66× to 6.65× and fork over paged from 1.44× to 1.42×. At 400k slots, where static batching takes 512 steps and fork 517, fork over static falls from 2.2× to 2.1× and fork over paged from 1.28× to 1.26×. Paging's own gains on the main workload go the other way (paged over contiguous 1.43× to 1.46×), because paged steps run more sequences and a fixed cost is a smaller share of each. So the modeled gains for fork are slightly optimistic, not conservative.

## Things I didn't expect

**The floor.** Once group fork removes memory pressure, the batch takes 517 steps against a longest completion of 512 tokens. No engine can beat that floor, and a GRPO step cannot finish before its slowest rollout. Past that point, serving tricks only make the other completions cheaper. The straggler has to be dealt with at the RL level: partial rollouts carried over to the next step, asynchronous generation, or tighter length limits.

**Publish timing decides whether prefix caching shares anything within a group.** I expected automatic prefix caching to be roughly equivalent to an explicit fork. With the obvious implementation, registering a block's hash once its K/V have been computed, it recovered under half of the redundant prefill, because about half of a group's siblings are admitted in the same step as its first one (117 of the 224 later siblings in the main run; all 8 together in only 6 of 32 groups). Moving registration to allocation time was a small change, but it broke my original invariant checker, which asserted that no shared block is ever written. The correct invariant is narrower: a shared block may be filled for the first time, but a slot it already holds is never overwritten.

**Page faults belong outside the timed steps.** An early version gathered blocks into a fresh tensor on every call. The current one gathers into a preallocated workspace that is reused across layers and steps, so gathers don't keep faulting in new pages. The KV pool gets the same treatment: `torch.empty` hands back pages that are not mapped until first written, so the pool and the workspace are both written once at construction. The workspace is sized to the pool, though, and one decode bucket can gather more blocks than the pool holds, through padding and, in the engines that share blocks, a group's prompt blocks gathered once per child. When that happens the workspace is regrown once, unfilled, and its new pages fault in during an early timed step. In the main table that happens in every engine except contiguous reservation, somewhere between step 5 and step 31. It costs one round of faults on the new workspace, which is small next to a 30-second run.

## Limitations

- The model is tiny and the workload is short: prompts of 64 to 256 tokens, outputs with a median of 96 and a cap of 512. Reasoning-style RL produces outputs ten to a hundred times longer. That makes KV memory, and therefore paging and preemption, matter more than they do here, and it makes the prompt a smaller share of the work, which shrinks what fork saves on prefill.
- Output lengths are forced, not chosen by the model. That keeps cost independent of the weights (apart from prefix-cache hits after preemption, see "Reproduce"), but it also means no correlation between a prompt and how long its completions run. In real rollouts some prompts produce long completions for the whole group, which makes the straggler effect worse.
- Preemption works on single sequences. A preempted child of a fork loses its share of the prompt, unless the prefix cache still has the blocks. Preempting whole groups would be the better policy for GRPO, where a group is only useful once all of it is done.
- Eviction from the prefix cache is plain LRU over blocks. Blocks are released tail first, so a cached prefix loses its end before its start, but nothing like SGLang's radix tree tracks which prefixes are worth keeping.
- The cost model is a roofline and nothing more (see `fanout/costmodel.py`).
- The CPU engine has no fused attention kernel, no CUDA graphs and no overlap of scheduling with compute. Its absolute tokens/s are not interesting.

## Reproduce

```
pip install torch numpy matplotlib 'pytest>=7'
python3 -m pytest -q
scripts/train.sh            # optional, 12 min: byte-level model on your stdlib source
scripts/bench.sh            # about 25 min on 4 cores: results/, figures/, README tables
python3 scripts/profile_step.py
python3 scripts/sample.py   # needs the checkpoint
```

Every cost is deterministic given the seeds, and so is every number the cost model produces: prompt tokens, KV held, steps, preemptions, modeled throughput and modeled latency. Only the measured CPU tokens/s depends on the machine. `bench.sh` runs the two timed experiments (the main table and the gather ablation) alone and then runs the sweeps as four parallel single-threaded processes, so the CPU columns in the sweep tables were measured under that load. The numbers in this README came from a shared 4-core Xeon VM with other jobs running, so every CPU column is noisy. Without a checkpoint, the benchmarks use a seeded random init. Output lengths are forced, so almost every cost is the same. The exception is the prefix cache under preemption: block hashes cover sampled tokens too, so what a recomputed sequence finds in the cache depends on what was sampled, and the memory sweep's fork + prefix cache cells that preempt (8k and 16k) move slightly with the weights.

## Layout

```
fanout/
  model.py          byte-level GPT with RoPE; GPT.forward is the no-cache reference
  sequence.py       Request, Sequence, SamplingParams
  block_manager.py  ref-counted allocator, content-hash prefix cache, LRU of evictable blocks
  kv_cache.py       paged K/V tensors, block gather, decode/prefill attention
  scheduler.py      continuous batching, chunked prefill, preemption, copy-on-write, fork
  runner.py         one step: flat batch, length-bucketed decode attention
  engine.py         the paged engine, stats, offline/online loops
  static.py         static batching baseline
  sampler.py        batch-invariant temperature/top-p sampling
  costmodel.py      roofline replay and the model clock
  workload.py       GRPO-style workloads, Poisson arrivals
  corpus.py         stdlib source as training data and prompts
  reference.py      slow reference generation for tests
scripts/            bench, plots, report, train, sample, profile
tests/              equivalence, scheduling, allocator, sampler
```

## License

MIT, see `LICENSE`.
