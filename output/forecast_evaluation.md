# 1-hour spread forecast accuracy (30 unseen fires)

| Method | ROC-AUC | IoU (overlap with real burned area) |
|---|---|---|
| Simple guess (grow 2 cells all around) | 0.824 | 0.492 |
| **Real-data spread model (logistic regression), run forward** | **0.965** | **0.611** |

IoU = cells predicted AND burned ÷ cells predicted OR burned (1.0 = perfect).
