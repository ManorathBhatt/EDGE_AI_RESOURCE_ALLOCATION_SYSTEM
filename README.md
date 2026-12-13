# Edge-AI Adaptive Scheduler Selection for IoT Workloads

A decision layer that sits *above* conventional task schedulers. Instead of writing yet another scheduling policy, this project learns — from workload, resource, infrastructure and distance features — which of four existing policies (FCFS, Min-Min, Priority, Round Robin) performs best on a given Edge–Cloud scenario, and predicts it before the first task is dispatched.

Simulation is done with [PureEdgeSim](https://github.com/CharafeddineMechalikh/PureEdgeSim) 3.0.0 (GPL-3.0); the AI layer, dataset generation and model training are this project's contribution.

Final-year B.Tech project, Department of Computer Engineering, G.H. Raisoni College of Engineering and Management, Pune (team of three, guide Prof. S. Badiger).

---

## How it works

```
PureEdgeSim scenario (architecture × edge-device count × workload)
        │
        ├── runs FCFS, Min-Min, Priority, Round Robin under identical conditions
        │
        ▼
SimulationMetricsCollector ──► ScenarioMetrics per run
        │                        (success rate, makespan, energy, average delay)
        ▼
AlgorithmEvaluator ──► min-max normalise the 4 metrics per scenario,
        │              weighted score (0.40 success, 0.25 makespan,
        │              0.20 energy, 0.15 delay) ──► label = best policy
        ▼
FeatureExtractor ──► 28-field FeatureVector (workload, resource, infrastructure,
        │              distance), plus weighted-distance terms
        ▼
AdaptiveDatasetBuilder ──► adaptive_dataset.csv   (432 scenario observations)
        │
        ▼
ml/train_model.py ──► Bagging classifier (30 features) ──► scheduler_model.pkl
        │
        ▼
ml/visualize_results.py ──► ml/results/ (figures + metrics tables)
```

## Results

**Model comparison — single stratified 80/20 split, 87 held-out scenarios, all 30 features:**

| Model | Accuracy | Precision | Recall | F1 | Balanced acc. |
|---|---|---|---|---|---|
| **Bagging** | **80.46** | 80.03 | 80.46 | 79.99 | 58.26 |
| Gradient Boosting | 79.31 | 77.74 | 79.31 | 78.33 | 55.14 |
| Random Forest | 73.56 | 72.46 | 73.56 | 72.58 | 49.31 |
| Hist Gradient Boosting | 73.56 | 72.47 | 73.56 | 72.97 | 51.94 |
| Decision Tree | 73.56 | 73.60 | 73.56 | 73.12 | 56.74 |
| Extra Trees | 64.37 | 62.65 | 64.37 | 63.45 | 44.24 |

The majority-class baseline on this split is **46.0%** (40 of the 87 held-out scenarios are labelled PRIORITY), so 80.46% is a real gain over guessing the most common scheduler — but the 58.26% balanced accuracy shows how much of that gain rests on the two large classes. Notice that Extra Trees, often strong on tabular data, is the weakest of the six here: 432 rows is small, and the label is a deterministic function of a handful of distance and workload features rather than a broad statistical signal.

**Tuned Bagging, group-aware 5-fold CV** (`ml/results/paper_results_summary.csv`):

| Metric | Value |
|---|---|
| Mean accuracy | 81.25% (±3.21) |
| Mean balanced accuracy | 61.62% (±5.09) |
| Mean macro F1 | 61.49% |
| Held-out fold accuracy | 82.76% |
| Held-out balanced accuracy | 64.65% |
| Held-out MCC / Cohen's κ | 0.7208 / 0.7178 |

The gap between accuracy and balanced accuracy is the honest headline: the label distribution is heavily skewed (Priority 200, Min-Min 176, Round Robin 40, FCFS 16), so a model can look good on accuracy while doing poorly on the rare classes. Most influential features are distance- and workload-derived (data-size-weighted distance, task-length-weighted distance, average task length).

Full write-up: *Edge-AI Based Resource Management System for IoT Applications* (Verma, Purbey, Bhatt, Badiger).

## Dataset

`adaptive_dataset.csv` — 432 rows × 29 columns, one row per simulated scenario.

| Property | Value |
|---|---|
| Observations | 432 (216 EDGE_ONLY + 216 EDGE_AND_CLOUD, CLOUD_ONLY excluded) |
| Edge devices per scenario | 10, 20, …, 90 |
| Label | `bestScheduler` — FCFS 16, MIN_MIN 176, PRIORITY 200, ROUND_ROBIN 40 |
| Features | 28 fields (27 numeric + the `architecture` label); `edgeNodeCount`, `cloudNodeCount`, `edgeToCloudRatio` are constant in this configuration and dropped during training, leaving 24 numeric inputs |

`ml/train_model.py` one-hot encodes `architecture` and derives four ratio features (`compute_per_task`, `ram_per_task`, `storage_per_task`, `mips_per_edge_device`), giving 30 model inputs.

## Repository layout

```
PureEdgeSim/com/mechalikh/pureedgesim/
├── ai/
│   ├── FeatureVector.java             28 scenario fields (27 numeric + architecture)
│   ├── FeatureExtractor.java          builds a FeatureVector from live simulation state
│   ├── ScenarioMetrics.java           makespan, average delay, energy, success rate
│   ├── SimulationMetricsCollector.java  reads metrics from the finished simulation
│   ├── ScenarioResultsCollector.java  keeps features + per-scheduler metrics per scenario
│   ├── AlgorithmEvaluator.java        weighted multi-objective score → best scheduler label
│   ├── AdaptiveDatasetBuilder.java    writes adaptive_dataset.csv (fresh file per experiment)
│   ├── DatasetGenerationManager.java  façade used by the simulation
│   ├── FeatureExtractorTest.java      JUnit tests
│   └── RandomForestPredictor.java     placeholder (model inference is not wired back into the simulator)
├── taskorchestrator/
│   ├── AIResourceOrchestrator.java    464 lines: FCFS (edge-first, cloud fallback), Min-Min, Priority, Round Robin
│   ├── DatasetGenerator.java          per-task CSV logging
│   ├── DefaultOrchestrator.java       upstream trade-off orchestrator
│   └── Orchestrator.java
├── simulationmanager/                 SimulationThread + DefaultSimulationManager call the collectors
└── dataset.csv                        85,788 logged per-task records (14 numeric columns, no header)

ml/
├── train_model.py               Bagging + RandomizedSearchCV over group-aware folds
├── analyze_dataset.py           class distribution / leakage sanity checks
├── visualize_results.py         every figure in ml/results/
├── scheduler_model.pkl          trained model (joblib), 11 MB
├── label_encoder.pkl            label mapping
└── results/                     figures (PNG + PDF) and metrics tables

adaptive_dataset.csv             the 432-row training set
docs/PureEdgeSim-README.md       upstream simulator documentation (unchanged)
```

## Running it

**Simulation** (JDK 8+, Maven):

```bash
mvn clean package
mvn exec:java -Dexec.mainClass="com.mechalikh.pureedgesim.MainApplication"
```

Scenario parameters live in `PureEdgeSim/settings/` and `PureEdgeSim/examples/Example*_settings/` (`simulation_parameters.properties`, `edge_devices.xml`, `edge_datacenters.xml`, `cloud.xml`, `applications.xml`). Run outputs land in `PureEdgeSim/output/` (ignored by git).

> **Careful:** `AdaptiveDatasetBuilder` deletes `adaptive_dataset.csv` when a run starts, so the dataset is rebuilt from scratch every experiment. A run that is interrupted leaves a partial dataset behind — commit or copy a complete one before starting a new experiment.

**Training** (Python 3.10+, `pandas`, `numpy`, `scikit-learn`, `joblib`):

```bash
cd ml
python train_model.py        # reads ../adaptive_dataset.csv, writes scheduler_model.pkl
python visualize_results.py  # writes ml/results/
```

## Status and known gaps

- **The six-model comparison table came from an exploration notebook** (stratified 80/20 split), not from `ml/train_model.py`, which trains the tuned Bagging model only. That notebook is not committed here, so those rows are the one set of numbers in this README that cannot be regenerated from the repository; the Bagging group-aware CV figures at the top of this section can.
- **The trained model is not wired back into the simulator.** `AIResourceOrchestrator` exposes a `RANDOM_FOREST` case, but `randomForest()` delegates to the default orchestrator; `RandomForestPredictor` is an empty placeholder. Everything up to "predict which policy wins" is measured offline in Python, not used online during simulation.
- **Results are in-distribution.** All 432 scenarios come from the same simulator configuration family; nothing here has been validated on a real edge deployment.
- **Hyperparameters and seeds are fixed** (`random_state=42`), and the search ran with 40 sampled configurations — good enough to compare models, not enough to claim optimality.
- `dataset.csv` is per-task logging from a five-node configuration; it is not the 432-row scenario table.

## Credits and licence

PureEdgeSim is © Charafeddine Mechalikh and contributors, GPL-3.0 (see `LICENSE`); this repository is a derivative work distributed under the same licence. Upstream documentation is preserved at `docs/PureEdgeSim-README.md`.
