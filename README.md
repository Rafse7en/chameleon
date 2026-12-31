<div align="center">

# Chameleon

**Experimental local image protection tools that measure what they do.**

Chameleon strips metadata, perturbs pixels and face regions, and verifies the result, entirely on your machine. No uploads, no accounts, no tracking.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Rafse7en/chameleon)](https://github.com/Rafse7en/chameleon/releases)
[![tests](https://github.com/Rafse7en/chameleon/actions/workflows/tests.yml/badge.svg)](https://github.com/Rafse7en/chameleon/actions/workflows/tests.yml)

**[Download v2.2.0](https://github.com/Rafse7en/chameleon/releases/tag/v2.2.0)** · [cybersalazar.com](https://cybersalazar.com)

Built by CyberSage Technologies.

</div>

## Run it

Windows: double-click `run_chameleon.bat` and drop images on it. Dependencies (NumPy, Pillow, OpenCV) are checked and offered for install. See [SETUP.md](SETUP.md).

```
python Chameleon_Engine.py input.jpg -o output.jpg --mode balanced --verify
```

## Two tools

### Chameleon Engine v2.2.0

The full-frame pipeline. Modes: `subtle`, `balanced`, `strong`, `max`. Strong and Max add visible face-region warp and landmark dazzle. Adaptive mode escalates geometry in a closed loop against the YuNet detector until the detection score drops, keeping only candidates that measurably improve.

Hardened in v2.2.0:

- **Per-image seed derivation.** Perturbation patterns derive from your image's hash, so no two images share a pattern and no fixed seed can be learned and inverted.
- **Verified model download.** The optional YuNet model is pinned by SHA-256; a mismatched download is discarded, never executed.
- **Atomic writes.** Output lands via temp file and rename. A crash never leaves a partial or corrupted master.
- **Input guards.** Format allowlist and a 100-megapixel decompression-bomb cap. Output can never overwrite your original.
- **JSON run reports** with `--report` for batch pipelines and audit trails.

### Chameleon Defense

The quality-gated, face-local pipeline. Detects faces with MTCNN, works only inside soft face regions, leaves background pixels untouched, and rejects any checkpoint that fails PSNR, SSIM, high-frequency, periodicity, or background-preservation gates. Writes PNG, JSON measurement report, and comparison preview. No face detected means an unchanged copy and an honest `no_face_no_change` status.

Modes: `gentle`, `balanced`, `strong`. Design and sample measurements: [DEFENSE_README.md](DEFENSE_README.md).

```
.venv-defense\Scripts\python.exe Chameleon_Defense.py photo.jpg --mode gentle
```

## Tests

```
python -m unittest -v test_chameleon_audit.py
.venv-defense\Scripts\python.exe -m unittest -v test_defense.py
```

Engine audit suite: 9 tests covering model failure handling, format rejection, atomic saves, and hash pinning.

## Data handling

Everything runs locally. On first use the tools may download public model files (YuNet ONNX, Defense weights) into `Chameleon_Toolkit`. Those are runtime caches, not part of this package, and the YuNet download is hash-verified before use.

## License

MIT. See [LICENSE](LICENSE). Third-party software and model weights keep their own terms: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Built by CyberSage Technologies. https://cybersalazar.com

*Chameleon is experimental software. Results vary by image and model, and no protection method is absolute.*
