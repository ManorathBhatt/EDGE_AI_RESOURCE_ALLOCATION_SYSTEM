# Scheduler-Selection Model — Final Results

**Model:** Bagging Classifier (Decision Tree base learners)
**Cross-validation:** 5-fold StratifiedGroupKFold (group-aware, prevents leakage from duplicate feature rows)
**Features (30):** totalTasks, averageTaskLength, stdTaskLength, averageRequestSize, averageOutputSize, averageContainerSize, averageMaxLatency, averageTaskArrivalRate, taskLengthCV, taskTypeDiversity, averageMips, totalMips, averageAvailableRam, totalAvailableRam, averageAvailableStorage, totalAvailableStorage, edgeDeviceCount, computeCapableEdgeDeviceCount, tasksPerEdgeDevice, workloadToCapacityRatio, averageDistanceToNearestEdgeDatacenter, stdDistanceToNearestEdgeDatacenter, taskLengthWeightedAverageDistance, dataSizeWeightedAverageDistance, compute_per_task, ram_per_task, storage_per_task, mips_per_edge_device, architecture_EDGE_AND_CLOUD, architecture_EDGE_ONLY

**Best hyperparameters:**

- `n_estimators`: 500
- `max_samples`: 1.0
- `max_features`: 0.5
- `estimator__max_depth`: 20
- `estimator__class_weight`: None
- `bootstrap`: False

| Metric | Value |
|---|---|
| Mean Accuracy (group-aware CV) | 81.25% (± 3.21) |
| Mean Balanced Accuracy (group-aware CV) | 61.62% (± 5.09) |
| Mean Macro F1 (group-aware CV) | 61.49% |
| Held-out Fold Accuracy | 82.76% |
| Held-out Fold Balanced Accuracy | 64.65% |
| Held-out Fold Matthews Correlation Coefficient | 0.7208 |
| Held-out Fold Cohen's Kappa | 0.7178 |
