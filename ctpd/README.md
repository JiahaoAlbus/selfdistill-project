# CTPD — Learn More, Lose Less
A December 2026 research upgrade to the 2025 self-distillation project. Research lead: Huang Jiahao; ChatGPT (MONSTER) assisted implementation, experiment operation and reporting. This branch is the **December 26 archival integration** of actual CTPD research performed December 24–25. It does not purport to reconstruct original commit dates or a Lineage history.
## Results
Controlled teacher corruption, frozen DINOv2 features, 2,048 species, 102,400 examples, 3 seeds and 78 GPU arms. In severe corruption the paired harmful-flip count decreased from 9,557 to 811 (91.51% reduction), and mean accuracy increased from 61.123% to 73.913%. Clean-condition accuracy change is uncertain. These are controlled results, not universal guarantees.
## Try the results
Open results.html in a local browser. Run python verify_metrics.py in this directory to recompute the reported suppression percentage from the recorded counts. No install or GPU required.
The Devpost judge-only ZIP provides a verified three-head feature-level demo, actual frozen weights, a synthetic smoke-test feature and full evidence. The original full seven-head demo source is archived here; it requires the separately packaged weights, matching labels and metadata. The synthetic example tests real numerical inference, not accuracy. Raw photo inference parity has not been verified.
## Reproduce
Archived executed code in reproduce/; see protocol.json and DEMO-PROVENANCE.md. GPU runs require frozen DINOv2 features extracted from the iNaturalist 2021 Mini train archive, 2,048 classes selected with seed 82512026 independent of prior 512 classes, 50 examples per class, and fitting/probe/development/test split. The archive supplied privately to judges includes raw predictions, training logs, splits, reports, Digits controls, and detailed reproduction documentation. Raw images and feature cache are not redistributed.
## Limitations
Controlled teacher errors, frozen backbone, linear student, conditional species bootstrap, and a secondary Digits check that did not exceed supervised continuation accuracy. No world-first claim. The original 2025 main branch is unchanged.
