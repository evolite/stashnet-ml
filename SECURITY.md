# Security

## What stashnet-ml does on your computer

- **Listens on `127.0.0.1:3003` only**, unless you start it with `--host`. Like Immich ML it has no login: anyone who can reach the port can send it pictures. Don't expose it to the internet.
- **Connects only to download the model files, the first time:** `huggingface.co` (faces and search, at a pinned git revision) and `modelscope.cn` (OCR, RapidOCR's v3.10.0 files), or this project's GitHub releases when ModelScope can't be reached. Each file is checked against a pinned SHA-256 (in `stashnet_ml/models.py`); a file that doesn't match is deleted and not used. `stashnet-ml --verify` checks the files on disk at any time.
- **No telemetry, no updates, no other network traffic.** Pictures and texts it receives are processed in memory and not stored.
- Requests over 64 MB are refused.

## Verify a download

Every Windows release has `stashnet-ml.exe`, an SBOM (`stashnet-ml.cdx.json`, CycloneDX) and `SHA256SUMS.txt`, built by GitHub Actions from the tagged commit.

- **Provenance** (proves the exe was built by this repo's release workflow, from which commit):

  ```
  gh attestation verify stashnet-ml.exe --repo evolite/stashnet-ml
  ```

- **Checksum:** `Get-FileHash stashnet-ml.exe` (PowerShell) and compare with `SHA256SUMS.txt`.

The exe isn't code-signed, so Windows SmartScreen may warn the first time ("More info" → "Run anyway"). The attestation above is the way to check it.

## How it's checked

On every push and pull request, and weekly:

- **Trivy** scans the locked dependencies (`uv.lock`), secrets and configuration; fixable HIGH or CRITICAL findings fail the build. Results are in the repo's Security tab.
- **CodeQL** (security-extended) analyses the Python code and the workflows.
- **ruff** lints with the bandit security rules (`S`), and the tests run on Linux, Windows and macOS.
- **Dependabot** proposes dependency and action updates. All actions are pinned to commit SHAs, and Trivy runs from an image pinned by digest.

Releases only build when the Trivy gate passes and the tests pass, and the exe is smoke-tested before it's attached.

## Reporting a vulnerability

Use **Security → Report a vulnerability** on GitHub (private). Please don't open a public issue for security problems.
