![Vision Precision Benchmark](docs/cover.svg)

# Matched synthetic vision precision benchmark

A reproducible four-class synthetic wafer map CNN with brightness centering and augmentation. Prior audited, locally created fixture copied byte-for-byte as `fixture_source.py`, original SHA 428a82e250cdcdb3d28d3a968a81c3d565b12fd0ba1a75d1935485ffea29eb6b. No real lab/wafer/customer data. Single training run, fixed epochs/seed, 1600 train, 400 independent observer calibration, 800 disjoint test patterns, stressed test uses the same held-out patterns; identical FP32 state used for FP16 and INT8. Actual CPU INT8 oneDNN quantized fused convolutions and linear (qint8 weights), not pseudo quantization. CPU INT8 must be compared to CPU FP32; GPU FP16 to GPU FP32. GPU INT8 not run because confirmed installed kernel path unavailable. Tiny model timing may be dispatch-bound. No claim of deployed factory accuracy.

Requirements: Python 3.12, NumPy, PyTorch 2.11.0+cu128 and oneDNN supported quantization (versions stored in result). `python -B vision.py --device cuda --out new_results.json` to create a new run only when no game/model service is using GPU; use `--device cpu` if no CUDA (then GPU conditions absent). Avoid overwriting original checkpoint/results; use a new directory. `python -B validate.py` independently verifies the saved four-condition result (6,400 predictions, 2,400 synchronized timings and confusion matrices). Eager quantization currently emitted deprecation warning; future PyTorch may require torchao. This implementation is pinned to measured installed version.

Actual normal accuracy 100% each; stress 74.875% all four (not all individual predictions necessarily equal). Batch32 resident-input median GPU FP32 0.2825 ms vs FP16 0.2726 ms; CPU FP32 3.1451ms vs INT8 1.42355ms. Batch1 CPU INT8 slower than FP32: 0.30515 vs 0.2079ms. End-to-end transfers and loading excluded, sequential profile order, no power measure. Single fixed seed, synthetic classification: no detector mAP or production speed claim.

The source-only portable bundle omits the local checkpoint; use python -B validate.py --no-checkpoint to verify saved predictions/timing. The original local validation verified the checkpoint digest. Re-training creates a new checkpoint.


## Publication scope
Personal educational home-lab project, AI-assisted implementation and verification. Results are limited to the stated experiments, not production guarantees. Original implementation and approved synthetic fixtures/aggregate measurements are published; private data and third-party model weights, binaries and media are not. Dependencies and upstream sources retain their own licenses. No open-source license is granted for the original code by this portfolio publication.

**Verification:** [local checks and limits](VERIFICATION.md).
