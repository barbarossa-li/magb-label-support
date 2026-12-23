# Ball Q V23 publication and independent readback verification
Date: 2026-12-23

## Published release
- Repository: https://github.com/barbarossa-li/magb-label-support
- Fixed release commit: `ff58941baa67b70375b3d78f791ac853c219dfe9`
- Release folder: https://github.com/barbarossa-li/magb-label-support/tree/ff58941baa67b70375b3d78f791ac853c219dfe9/ball_q/v23
- Source private reviewer archive (corrected V21 evidence, unchanged in V23): 52,206,167 bytes; SHA-256 `59d0e8d106d8545655594d6eaa3c94771404f20d0a5f4e2f0def16d2a2f414b5`.
- Public archive: 51,281,908 bytes; SHA-256 `9d8c8931fbe50d5dfe6bdb186b58c4d1cedd7ae57b4a85504311d261ce39c57c`.
- Private manuscript PDF and TeX source archive omitted. Original third-party data, code and models are not distributed. The release includes derived score evidence and simulated anomaly indicators.
- The commit comparison reported 55 added files and only 8 added lines in the pre-existing README; no historical files were deleted or replaced.

## Checks
1. Every one of the 49 distributed binary parts matched its expected Git blob SHA at upload and download.
2. A fresh checkout using the public HTTPS Git URL with interactive credentials disabled and an empty credential helper succeeded. The checkout resolved to the fixed release commit. The public checkout's assembly entry passed all part hashes, full ZIP SHA-256 and ZIP integrity; the assembled bytes exactly matched the archive independently obtained through the repository connector.
3. Clean extraction of the remotely obtained archive and execution of `python verify_reviewer.py --out ../verification`: PASS (493 manifested files, 336 primary vectors, 48 capacity checks, 280 Flow-CAD vectors, 316 historical primary vectors, 96 historical timing vectors and 288 timing records, 4 QCAD-compatible vectors covering 22,294 objects, 180 budget metric records, 216 budget timing records). Largest Flow-CAD metric discrepancy: 3.3306690738754696e-16.
4. `python recompute_primary.py --source-dir /path/to/pinned/QCAD --out ../fresh_full --full` run from the freshly extracted remote archive with locally retained, independently hash-verified pinned input files: PASS. Nine input files, 48 conditions, 336 fresh vectors, 336 bitwise equal; maximum absolute score error 0.0, maximum metric error 1.1102230246251565e-16.

## Scope
This verifies the archived numerical evidence and fresh primary scoring, not a fresh external-model training run or hardware timing replication. The main numerical evidence was corrected in V21 and remains the evidence for V23/V24. No journal acceptance or submission is implied. Original dataset use, institutional ethics and author approvals remain subject to the relevant requirements.
