# Offline research artifacts

Start with [the implementation report](implementation_report.md),
[scripted results](research_report.md), [selected headline metrics](headline_metrics.json),
[source and artifact manifest](manifest.json), [quality gate](quality_gate.json) and
[decision ledger](rulings.md). These artifacts grant no training eligibility, reward or authority.
Actual model behavior, learned uncertainty research and source-paper reproduction are **NOT_RUN**.

The manifest pins the corrected source commit. The complete summary, public actor inputs and
raw evaluator episodes are compressed with standard gzip/XZ. Hashes cover both the archive
and its decompressed bytes. Evaluator files contain hidden labels; never supply them to actors.
For example, from the repository root:

```python
import gzip
import json
import lzma
from pathlib import Path

root = Path("docs/experiments/expectation_exposure")
summary = json.loads(gzip.decompress((root / "summary.json.gz").read_bytes()))
with lzma.open(root / "episodes.jsonl.xz", "rt") as stream:
    first_evaluator_episode = json.loads(next(stream))
```

Reproduce on CPU, using a fresh output directory:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m evaluation.run_expectation_exposure --enabled \
  --output /tmp/expectation-exposure-full --roots-per-partition 2 --seeds 17 29
```

Recorded timings/allocation peaks vary across machines and are not deterministic checksums.
World roots, configurations, actions, outcomes and seeded attribution estimates are reproducible.
The separately enabled optional CPU path is illustrated by the two-step optimizer tests:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/test_exposure_learned.py tests/test_exposure_training_entrypoint.py
```

Those checks update tiny local model weights in temporary directories. They validate objective
plumbing and isolation; they do not train or evaluate an EXPOSURE research agent.
