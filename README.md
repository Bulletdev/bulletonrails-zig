
```
>            ██████╗ ██╗   ██╗██╗     ██╗     ██████╗████████╗ 
>            ██╔══██╗██║   ██║██║     ██║     ██╔═══╝╚══██╔══╝
>            ██████╔╝██║   ██║██║     ██║     █████╗    ██║  
>            ██╔══██╗██║   ██║██║     ██║     ██╔══╝    ██║  
>            ██████╔╝╚██████╔╝██████╗ ██████╗ ██████╗   ██║  
>            ╚═════╝  ╚═════╝ ╚═════╝ ╚═════╝ ╚═════╝   ╚═╝  
              on Rails - Rinha de Backend 2026
```

<div align="center">

[![Auto-merge participant submission](https://github.com/zanfranceschi/rinha-de-backend-2026/actions/workflows/auto-merge-participant.yml/badge.svg)](https://github.com/zanfranceschi/rinha-de-backend-2026/actions/workflows/auto-merge-participant.yml)

[![Zig Version](https://img.shields.io/badge/zig-0.16.0-F7A41D?logo=zig)](https://ziglang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

</div>

---

```
╔═════════════════════════════════════════════════════════════════╗
║  bulletonrails-zig - Rinha de Backend 2026                      ║
╠═════════════════════════════════════════════════════════════════╣
║  Fraud detection API - exact KNN with AVX2 inline assembly      ║
║  IVF K=2560 - pair-SoA vpmaddwd - epoll busy poll - fd-passing  ║
║  1 CPU / 346 MB - 2 instances - zero alloc hot path             ║
╚═════════════════════════════════════════════════════════════════╝
```

---

```
┌─────────────────────────────────────────────────────────────────┐
│  01 - What is this                                              |
│  02 - How it works                                              │
│  03 - Tech stack                                                │
│  04 - Architecture                                              │
│  05 - Quick start                                               │
│  06 - Performance                                               │
│  07 - Submission                                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## 01 - What is this

Submission for [Rinha de Backend 2026](https://github.com/zanfranceschi/rinha-de-backend-2026) - a competition to build a fraud detection API under extreme resource constraints (1 CPU, 350 MB).

Receives a card transaction, decides in real time whether it is fraudulent using vector similarity search against 3M labeled reference transactions. 
Written in Zig 0.16.0 with zero allocations on the hot path, AVX2 inline assembly for SIMD distance computation, and a custom load balancer with fd-passing to eliminate proxy overhead.

---

## 02 - How it works

```
POST /transactions
        |
        v
  json.zig - sequential single-pass parser
  ─────────────────
  Cursor-based: indexOfPos from current position.
  Fast float parser (manual, no std.fmt.parseFloat).
  Extracts 14 fields from nested JSON. Zero allocations.
        |
        v
  vec.zig - quantize to [16]i16
  ─────────────────
  buildVector: normalize + quantize (SCALE=10000).
  mccRisk lookup, dayOfWeek via Rata Die, tsToEpoch.
  Output: [16]i16 vector (14 dims + 2 padding lanes).
        |
        v
  knn.zig - searchExact (3-phase KNN)
  ─────────────────
  Phase 1: selectClusters - find nearest centroids via
           AVX2 vpmaddwd against centroid blocks.
  Phase 2: scan seed clusters (default 2), check confidence.
           If top-5 is unanimous + close -> early exit.
           If cluster is pure (all legit or all fraud) -> fast path.
           If verdict is clear + no opposing clusters nearby -> exit.
  Phase 3: repair - bbox lower bound pruning, radius pruning,
           sort candidates by lower bound, scan with budget limit.
  Mathematically guarantees exact KNN.
        |
        v
  server.zig - pre-built comptime response
  ─────────────────
  6 possible responses built at comptime.
  Single write per request. Zero formatting at runtime.
        |
        v
  { "approved": bool, "fraud_score": float }
```

### The 14 dimensions

| idx | field                   | formula                                    |
|-----|-------------------------|--------------------------------------------|
|  0  | `amount`                | `clamp(amount / 10000, 0, 1) * SCALE`      |
|  1  | `installments`          | `clamp(installments / 12, 0, 1) * SCALE`   |
|  2  | `amount_vs_avg`         | `clamp(amount / avg, 0, 10) / 10 * SCALE`  |
|  3  | `hour_of_day`           | `hour / 23 * SCALE`                        |
|  4  | `day_of_week`           | `dow / 6 * SCALE`                          |
|  5  | `minutes_since_last_tx` | `clamp(min / 1440) * SCALE` or SENTINEL    |
|  6  | `km_from_last_tx`       | `clamp(km / 1000) * SCALE` or SENTINEL     |
|  7  | `km_from_home`          | `clamp(km / 1000) * SCALE`                 |
|  8  | `tx_count_24h`          | `clamp(count / 20) * SCALE`                |
|  9  | `is_online`             | `SCALE` or `0`                             |
| 10  | `card_present`          | `SCALE` or `0`                             |
| 11  | `unknown_merchant`      | `SCALE` if not in known_merchants, else 0` |
| 12  | `mcc_risk`              | lookup table, default 0.15                 |
| 13  | `avg_amount`            | `clamp(merch_avg / 10000) * SCALE`         |

### SIMD block layout (pair-SoA, 8-wide)

The index uses **pair-interleaved 8-wide blocks** with AVX2 `vpmaddwd` for distance computation. Each block stores 8 vectors as 7 pairs of dimensions packed into `I32x8`:

```
Block (8 vectors, 14 dims):
  pair[0] = [v0.d0|v0.d1, v1.d0|v1.d1, ..., v7.d0|v7.d1]  (I32x8)
  pair[1] = [v0.d2|v0.d3, v1.d2|v1.d3, ..., v7.d2|v7.d3]
  ...
  pair[6] = [v0.d12|v0.d13, v1.d12|v1.d13, ..., v7.d12|v7.d13]
```

The query is packed as `lo | (hi << 16)` per pair. `vpmaddwd` computes `a0*b0 + a1*b1` for each lane in one cycle - exactly the squared distance contribution of two dimensions. 7 pairs x 1 `vpmaddwd` = 14 dimensions in 7 cycles per 8 vectors.

```zig
// vec.zig - dist8 (inline assembly)
fn dist8(qp: *const [PAIRS]I32x8, blk: *const Block) [8]i64 {
    // vpmaddwd: multiplies pairs of i16, adds adjacent i32 results
    // 7 pairs covering 14 dimensions, 8 vectors per block
    ...
}
```

---

## 03 - Tech stack

```
╔══════════════════════╦══════════════════════════════════════════════════════╗
║  LAYER               ║  CHOICE                                              ║
╠══════════════════════╬══════════════════════════════════════════════════════╣
║  Language            ║  Zig 0.16.0                                          ║
║  HTTP server         ║  Custom epoll single-thread + TCP thread pool        ║
║  Load balancer       ║  Custom fd-passing via SCM_RIGHTS unix seqpacket     ║
║  KNN search          ║  IVF K=2560 exact KNN, 3-phase confidence search     ║
║  SIMD core           ║  AVX2 vpmaddwd inline asm, pair-SoA 8-wide blocks    ║
║  JSON                ║  Sequential cursor parser, fast manual float parse   ║
║  Index format        ║  Binary, 64-byte header, 64-byte aligned sections    ║
║  Preprocessor        ║  K-means++ (sample=200k, 15 Lloyd iters)             ║
║  Binary              ║  Static musl, stripped, FROM scratch                 ║
║  Container           ║  network_mode: none, cpuset, mlockall, busy poll     ║
╚══════════════════════╩══════════════════════════════════════════════════════╝
```

**Why custom LB with fd-passing?**

HAProxy copies every byte between client and backend sockets. Our LB accepts the TCP connection, reads whatever bytes already arrived (prefix), then passes the raw file descriptor to the backend via `sendmsg` + `SCM_RIGHTS`. The backend receives the fd + prefix and processes directly. Zero data copy, 0.02 CPU.

**Why epoll with busy polling?**

Single-thread epoll eliminates context switches between workers. `EPIOCSPARAMS` busy polling avoids the epoll_wait sleep/wake cycle for low-latency responses. When a complete request arrives in the fd-pass prefix (common case), the server processes it immediately without touching epoll at all - saving 3 syscalls per request.

**Why pair-SoA with vpmaddwd?**

The compiler's auto-vectorizer cannot reliably emit `vpmaddwd` for squared distance. By packing dimensions in pairs and using inline assembly, we guarantee the optimal instruction: 2 multiplies + 1 add per cycle per lane. 8 vectors x 7 pairs = 56 distance contributions in 7 cycles.

---

## 04 - Architecture

```
                      :9999 TCP
  k6 / test engine ── lb (custom, fd-passing)
                           |  round-robin via unix seqpacket
              ┌────────────┴────────────┐
              v                         v
         [ api 1 ]                  [ api 2 ]
       epoll single-thread        epoll single-thread
       core 0, 0.49 CPU           core 3, 0.49 CPU
       network_mode: none          network_mode: none
       /run/sock/api1.sock         /run/sock/api2.sock
       mmap index.bin              mmap index.bin
       mlockall + 900ms warmup     mlockall + 900ms warmup
```

### Resource allocation

```
╔══════════════╦══════════╦════════════╦════════════╗
║  Service     ║  CPUs    ║  Memory    ║  cpuset    ║
╠══════════════╬══════════╬════════════╬════════════╣
║  lb          ║  0.02    ║  16 MB     ║  1,2       ║
║  api1        ║  0.49    ║  165 MB    ║  0         ║
║  api2        ║  0.49    ║  165 MB    ║  3         ║
╠══════════════╬══════════╬════════════╬════════════╣
║  TOTAL       ║  1.00    ║  346 MB    ║            ║
╚══════════════╩══════════╩════════════╩════════════╝
```

Limit: 1 CPU / 350 MB. Used: 1.00 CPU / 346 MB.

Binary size: server ~5.5 MB, lb ~3.4 MB (stripped musl static).
Hot path: zero alloc. GC: none. All memory locked at startup.

### File structure

```
src/
  server.zig       - HTTP server (epoll + TCP thread pool modes)
  lb.zig           - Load balancer with fd-passing
  fdpass.zig       - SCM_RIGHTS helpers (sendFd, recvFd, unix sockets)
  knn.zig          - 3-phase KNN search (seed + confidence + repair)
  vec.zig          - AVX2 SIMD distance, vector quantization
  json.zig         - Sequential JSON parser with fast float parse
  index.zig        - Binary index format, mmap loader, buildSoA
  preprocessor.zig - Offline K-means++ index builder
```

---

## 05 - Quick start

<details>
<summary>Click to show</summary>

```bash
# Clone
git clone https://github.com/bulletdev/bulletonrails-zig
cd bulletonrails-zig

# Build and run (Docker)
docker compose up --build -d

# Wait for ready
until curl -sf http://localhost:9999/ready; do sleep 1; done && echo "ready"

# Test a legitimate transaction
curl -s -X POST http://localhost:9999/transactions \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "tx-1329056812",
    "transaction":      { "amount": 41.12, "installments": 2, "requested_at": "2026-03-11T18:45:53Z" },
    "customer":         { "avg_amount": 82.24, "tx_count_24h": 3, "known_merchants": ["MERC-003", "MERC-016"] },
    "merchant":         { "id": "MERC-016", "mcc": "5411", "avg_amount": 60.25 },
    "terminal":         { "is_online": false, "card_present": true, "km_from_home": 29.23 },
    "last_transaction": null
  }'
# Expected: {"approved":true,"fraud_score":0.0}

# Test a fraudulent transaction
curl -s -X POST http://localhost:9999/transactions \
  -H 'Content-Type: application/json' \
  -d '{
    "id": "tx-3330991687",
    "transaction":      { "amount": 9505.97, "installments": 10, "requested_at": "2026-03-14T05:15:12Z" },
    "customer":         { "avg_amount": 81.28, "tx_count_24h": 20, "known_merchants": ["MERC-008", "MERC-007", "MERC-005"] },
    "merchant":         { "id": "MERC-068", "mcc": "7802", "avg_amount": 54.86 },
    "terminal":         { "is_online": false, "card_present": true, "km_from_home": 952.27 },
    "last_transaction": null
  }'
# Expected: {"approved":false,"fraud_score":1.0}
```

**Local build (without Docker):**

```bash
# Requires Zig 0.16.0
zig build test                   # run unit tests
zig build server -Doptimize=ReleaseFast  # build server + lb

# Generate index (needs references.json)
zig build preprocessor -Doptimize=ReleaseFast
./zig-out/bin/preprocessor references.json index.bin 2560 200000 15

# Run
./zig-out/bin/server index.bin 9999 2 96 50 200
```

</details>

---

## 06 - Performance

### Search optimization path

```
Brute-force f32                    ->  baseline
+ IVF K=2560 cluster pruning       ->  visit <1% of vectors
+ pair-SoA vpmaddwd AVX2 asm       ->  7 cycles per 8 vectors
+ 3-phase seed/confidence/repair   ->  most queries exit after 2 clusters
+ cluster fast-path                ->  pure clusters skip scan entirely
+ verdict-aware early exit         ->  skip repair when verdict is clear
+ bbox lower bound + radius prune  ->  eliminate distant clusters cheaply
```

### Key design decisions

**seed=2**: scan only the 2 nearest clusters before confidence check. ~90% of queries have unanimous top-5 (all legit or all fraud) within these 2 clusters and exit immediately. The repair phase catches edge cases.

**CONFIDENT_DIST=1200^2**: aggressive early exit threshold. If the 5th-nearest neighbor is within distance 1200 and all 5 agree on the verdict, return without repair. Lower threshold = faster exit for easy queries.

**repair_block_budget=2048**: limits the worst-case scan for borderline queries. Combined with bbox lower bound pruning and radius pruning, most repairs scan far fewer blocks.

**Cluster fast-path**: before any block scan, if the nearest centroid is very close AND its cluster is 100% one class (all legit or all fraud) with at least 5 vectors, return immediately by scanning just that one cluster. This eliminates the entire confidence/repair pipeline for the easiest queries.

**Verdict-aware early exit**: after seed scan, if the verdict is already clear (<=1 fraud or >=4 fraud out of 5) and no unscanned cluster within bbox range contains the opposing class, return without repair.

---

## 07 - Submission

```
╔════════════════════════════════════════════════════════════╗
║  GitHub user:      bulletdev                               ║
║  Repo:             bulletonrails-zig                       ║
║  Submission ID:    bulletdev-zig                           ║
║  branch main:      source code                             ║
║  branch submission: docker-compose.yml at root             ║
╚════════════════════════════════════════════════════════════╝
```

To trigger the official test: open an issue with `rinha/test` in the description into the official rinha repository.

---

<div align="center">

Zig goes brrr

</div>
