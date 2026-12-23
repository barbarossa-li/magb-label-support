# Ball Q — V23 reproducibility materials

Companion to **Contextual Anomaly Detection via Granular-Ball Reference Sharing and Object-Level Scoring** (Chaoyang Li and Xiaohan Li). The V23 manuscript uses the corrected V21 experimental evidence; the historical numeric-ID Parkinson analyses remain clearly marked. This is a versioned research release, not a journal publication.

## Download and verify

Download the repository using **Code → Download ZIP** or `git clone https://github.com/barbarossa-li/magb-label-support.git`. Navigate to `ball_q/v23` and run:

```bash
python assemble.py
python -m zipfile -e Ball_Q_V23_reproduction.zip reproduction
cd reproduction
python -m pip install -r audit/core/requirements.txt
python verify_reviewer.py --out ../verification
```

The archive is split into numbered parts to ensure transport integrity. The assembly script validates each part and the entire ZIP against SHA-256. See [PACKET_README.md](PACKET_README.md) for full instructions, pinned upstream sources, fresh raw reruns and limitations. [LOCAL_VERIFICATION.json](LOCAL_VERIFICATION.json) records the pre-publication archive check.

- Archived evidence: 336 primary score vectors, 48 capacity checks, 280 paired Flow-CAD vectors, historical timing and comparator checks.
- Full fresh primary recomputation: obtain the pinned QCAD checkout independently, then run `python recompute_primary.py --source-dir /path/to/QCAD --out ../fresh_full --full`.
- Third-party raw datasets, upstream original code, private manuscript drafts and pretrained models are not distributed. The archive contains derived score evidence and simulated anomaly indicators. The upstream sources and data-use conditions are documented in the packet.
- Recorded timing results are not fresh timing measurements; the archive verifier does not refit external models.

The original MAGB-LS files in the repository root remain historical research artifacts and are not the Ball Q evaluation.
