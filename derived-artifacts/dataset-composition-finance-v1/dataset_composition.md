# LossBench finance-v1 dataset composition

**Status:** generated suite composition; zero inference; suite exposure only. CRITICAL counts are suite exposure, not evidence that any model erred on a CRITICAL task; outcome exercise must be read from each run artifact. For the committed seed-7 real-run replay, the cost/risk artifact reports zero CRITICAL errors, so that band is priced-in-theory but unexercised by those outcomes.

## eval split

Seed 7; tasks 3000; task manifest SHA256 `3b4dd40ae1ec1fe08ebb2758b72ac538e81a028759e9557de15ab212084f4760`.

| domain | LOW | MEDIUM | HIGH | CRITICAL | total | CRITICAL share |
|---|---:|---:|---:|---:|---:|---:|
| payment_repair | 246 | 358 | 266 | 130 | 1000 | 0.1300 |
| reconciliation | 548 | 177 | 275 | 0 | 1000 | 0.0000 |
| settlement | 153 | 336 | 332 | 179 | 1000 | 0.1790 |
| ALL | 947 | 871 | 873 | 309 | 3000 | 0.1030 |

## train split

Seed 101; tasks 1500; task manifest SHA256 `cea9d81070277fa1c89c0d80df2b0d60868bb9b75bc9b0a47269e3247f5c30eb`.

| domain | LOW | MEDIUM | HIGH | CRITICAL | total | CRITICAL share |
|---|---:|---:|---:|---:|---:|---:|
| payment_repair | 126 | 199 | 115 | 60 | 500 | 0.1200 |
| reconciliation | 287 | 93 | 120 | 0 | 500 | 0.0000 |
| settlement | 81 | 180 | 163 | 76 | 500 | 0.1520 |
| ALL | 494 | 472 | 398 | 136 | 1500 | 0.0907 |
