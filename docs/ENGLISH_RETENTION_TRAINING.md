# English continuation of a bilingual NanoDecision checkpoint

This recipe exercises the native classification and decision model. Start with a sealed
base model directory and a tensor-only continuation checkpoint derived from that
base. The training loop reuses the native proper loss, anchors against the supplied
continuation, and projects English updates against separate English and Korean
replay gradients.

Run from the repository root with the training dependencies installed. Use a new
output directory for each run. Keep caches, reports with private data, and model
weights outside the Git checkout.

```bash
python scripts/prepare_english_retention.py \
  --cache "$TRAIN_CACHE" --protected-cache "$PROTECTED_CACHE" \
  --replay-prepared "$ORIGINAL_PREPARED" --output "$RUN/prepared"

python -m nanodecision2.english_retention \
  --parent "$BASE" --seed-checkpoint "$CONTINUATION" \
  --cache "$TRAIN_CACHE" --prepared "$RUN/prepared/prepared.pt" \
  --out "$RUN/english" --steps 192 --eval-every 48 --bf16
```

`ORIGINAL_PREPARED` is the previous native continuation's tensor-only data file.
Its `replay` dictionary maps `(language, task)` pairs to training cache indices.
Its `cache_fingerprint` must identify the original training cache. The preparation
script checks those indices, excludes exact protected state-token overlap and
splits target rows by state group. Keep its data audit with the checkpoint.

Candidate files contain absolute values of updated tensors plus the parent model
hash, checkpoint identity and independent development metrics. They load against
the exact parent checkpoint that supplied their initial values.
