## Champion evaluation on the DVC-tracked test set

Model: `models:/overheat-predictor@champion`

| Class-1 metric | Value |
|---|---|
| Precision | 0.5359 |
| Recall | 0.9493 |
| F1 | 0.6851 |

Test rows: **19675** · positives: **1242** (**6.31%** of rows)

Confusion matrix: TN=17412 · FP=1021 · FN=63 · TP=1179

Accuracy is not reported on its own: overheating is rare, so a
predict-everything-normal model would score ~93.7%
while never warning the maintenance team once.

![confusion matrix](reports/confusion_matrix.png)
