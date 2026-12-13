package com.mechalikh.pureedgesim.ai;

import java.util.HashMap;
import java.util.Map;

public class ScenarioResultsCollector {

    /**
     * Stores workload features for each scenario.
     */
    private final Map<String, FeatureVector> featureMap;

    /**
     * Stores scheduler metrics for each scenario.
     *
     * Key:
     *      Scenario ID
     *
     * Value:
     *      Map<SchedulerName, ScenarioMetrics>
     */
    private final Map<String, Map<String, ScenarioMetrics>> metricsMap;

    private final AlgorithmEvaluator evaluator;

    private final AdaptiveDatasetBuilder datasetBuilder;



    public ScenarioResultsCollector() {

        featureMap = new HashMap<>();

        metricsMap = new HashMap<>();

        evaluator = new AlgorithmEvaluator();

        datasetBuilder = new AdaptiveDatasetBuilder();
    }

    public void addScenarioResult(
            int deviceCount,
            String architecture,
            String scheduler,
            FeatureVector featureVector,
            ScenarioMetrics metrics)  {

        String scenarioKey = buildScenarioKey(
                deviceCount,
                architecture);
        // Store feature vector only once
        featureMap.putIfAbsent(scenarioKey, featureVector);

        // Create scheduler map if it doesn't exist
        metricsMap.putIfAbsent(scenarioKey, new HashMap<>());

        // Store metrics for this scheduler
        metricsMap.get(scenarioKey).put(scheduler, metrics);

        System.out.println(
                "[Collector] Received " +
                        scheduler +
                        " for " +
                        scenarioKey);
    }

    private String buildScenarioKey(
            int deviceCount,
            String architecture) {

        return deviceCount + "_" + architecture;
    }

}