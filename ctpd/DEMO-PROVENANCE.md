# CTPD frozen representation / demo preflight
Checked from archived executed code and demo outputs, 2026-12-25. No compute rental or training.
- Model: facebook/dinov2-small, revision ed25f3a31f01632728cabb09d1542f84ab7b0056.
- Source: RACSD-original-evidence.zip / mesh_supervised.py, SHA256 c871c5edc2214ab4af7bd1275666779e7d54e1ee0c34273bc701b238dc4c9055.
- Preprocessing: torchvision Resize(256), CenterCrop(224), ToTensor(), Normalize((.485,.456,.406),(.229,.224,.225)); ImageFolder sorted category/sample indexes.
- BF16 CUDA autocast backbone -> last_hidden_state.float(); concatenate L2-normalized CLS token with separately L2-normalized mean of all patch tokens (384+384); save float16 feature cache. Archived GPU smoke logs twice report shape [2,768] on A6000.
- Head: 768 x 2048 matrix, logits computed as x @ w. Split species array maps local class index to original iNat ImageFolder class index. All 45 saved top-five entries in original demo smoke, CLI, web proofs independently match this mapping.
- Original classes.json SHA256 f58591bce438ba2fbfe2e577b6ad3b80422bbc63b0df573c7875dcf0bb2c8dfd; CTPD split.npz SHA256 c9e35d81d67b974e41a809951bd65ca1c40c6e4b21f055fc73a2bd8860ce6bdb.
- Raw images/full cached features absent from evidence archive. No matched image-feature pair here; raw-photo-to-logit numerical parity NOT_RUN. Keep recording and claims feature-only until matched archival photo/vector pairs are verified. CPU FP32 image output may differ from original BF16 encoding; a matching shape alone is insufficient.
- Head parameter count is not the full inference pipeline size. No claim of measured end-to-end speed or end-to-end vision training.
