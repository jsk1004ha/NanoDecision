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

For a separate English specialist run, `--hard-fraction .5` selects the half of
each English training task with the highest frozen-seed loss. The independent
development split and protected evaluation population are unchanged.

Evaluate the candidate with the original protection lock and the prior Korean
continuation report. The validator writes the frozen result before opening the
test split. If every candidate fails, the report retains all reasons and the test
split stays unopened.

```bash
python scripts/check_english_retention.py \
  --bundle "$BUNDLE" --bundle-manifest-sha256 "$BUNDLE_SHA" \
  --cache "$PROTECTED_CACHE" --confirmation-lock "$PROTECTION_LOCK" \
  --incumbent-report "$INCUMBENT_REPORT" --korean-reference "$KOREAN_REPORT" \
  --prepared "$RUN/prepared/prepared.pt" --candidate "$RUN/english/candidate-0192.pt" \
  --output "$RUN/protection.json" --confirmation-test
```

If shared updates introduce interference, the optional head fits probabilities
on the original training bank. Its exact task signatures come from the training
question and option tokens and are checked on development inputs. For the
rank-preserving incumbent-temperature recipe, retain the incumbent native
weights on all three English task signatures and the continuation on other inputs.
Both weight views share the unchanged tensors.

```bash
python scripts/fit_english_retention_head.py \
  --bundle "$BUNDLE" --bundle-manifest-sha256 "$BUNDLE_SHA" \
  --prepared "$RUN/prepared/prepared.pt" --candidate "$CONTINUATION" \
  --output "$RUN/temperature.pt" --incumbent-temperature
```

Use the same continuation as `--candidate` in the protection command and add
`--head "$RUN/temperature.pt" --incumbent-task topic --incumbent-task spam
--incumbent-task phishing`. The same arguments work with
`scripts/decide_english_retention.py`, which takes a normal request file via
`--input` and emits the standard decision response with the candidate identity.
Use `--preview` for a diagnostic request. Default serving mode requires the
completed confirmation audit via `--deployment-report`. A failure on the
independent confirmation split returns exit code 2 and leaves deployment blocked.

To use separately trained English weights, run
`scripts/select_english_native_scope.py` with the sealed `--bundle`,
`--bundle-manifest-sha256`, `--cache`, `--confirmation-lock`, `--prepared`,
one `--candidate` per specialist checkpoint, and `--output "$RUN/native-scope.json"`.
This selects only tasks that improve on the protected validation subset while
meeting each original task criterion. Evaluate the composite with
`--native-scope "$RUN/native-scope.json"` and a head fitted from the continuation
without `--incumbent-temperature`. The composite uses original weights for
other English target tasks and the bilingual continuation for the remaining
requests. The complete protected population and independent confirmation split
still determine eligibility.
