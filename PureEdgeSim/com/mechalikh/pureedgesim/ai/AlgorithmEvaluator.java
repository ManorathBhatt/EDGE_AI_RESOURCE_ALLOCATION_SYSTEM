package com.mechalikh.pureedgesim.ai;

import java.util.Map;

public class AlgorithmEvaluator {

    // Tune these based on what your project actually values.
    // Must sum to 1.0. Success rate is "higher is better"; the
    // other three are "lower is better" and get inverted below.
    private static final double W_SUCCESS = 0.40;
    private static final double W_MAKESPAN = 0.25;
    private static final double W_ENERGY = 0.20;
    private static final double W_DELAY = 0.15;

    /**
     * Returns the name of the best scheduling algorithm using a
     * normalized, weighted multi-objective score instead of a
     * strict lexicographic ranking. Normalization is done
     * per-scenario (min-max across the candidates in `results`),
     * so this only compares algorithms against each other within
     * the same scenario, not across scenarios.
     */
    public String evaluateBestScheduler(Map<String, ScenarioMetrics> results) {

        if (results == null || results.isEmpty()) {
            throw new IllegalArgumentException("No scheduling results available.");
        }

        double minSuccess = Double.MAX_VALUE, maxSuccess = -Double.MAX_VALUE;
        double minMakespan = Double.MAX_VALUE, maxMakespan = -Double.MAX_VALUE;
        double minEnergy = Double.MAX_VALUE, maxEnergy = -Double.MAX_VALUE;
        double minDelay = Double.MAX_VALUE, maxDelay = -Double.MAX_VALUE;

        for (ScenarioMetrics m : results.values()) {
            minSuccess = Math.min(minSuccess, m.getSuccessRate());
            maxSuccess = Math.max(maxSuccess, m.getSuccessRate());
            minMakespan = Math.min(minMakespan, m.getMakespan());
            maxMakespan = Math.max(maxMakespan, m.getMakespan());
            minEnergy = Math.min(minEnergy, m.getEnergyConsumption());
            maxEnergy = Math.max(maxEnergy, m.getEnergyConsumption());
            minDelay = Math.min(minDelay, m.getAverageDelay());
            maxDelay = Math.max(maxDelay, m.getAverageDelay());
        }

        String bestAlgorithm = null;
        double bestScore = -Double.MAX_VALUE;

        for (ScenarioMetrics m : results.values()) {

            double successNorm = normalize(m.getSuccessRate(), minSuccess, maxSuccess);
            // invert: lower makespan/energy/delay should score higher
            double makespanNorm = 1.0 - normalize(m.getMakespan(), minMakespan, maxMakespan);
            double energyNorm = 1.0 - normalize(m.getEnergyConsumption(), minEnergy, maxEnergy);
            double delayNorm = 1.0 - normalize(m.getAverageDelay(), minDelay, maxDelay);

            double score =
                    W_SUCCESS * successNorm +
                            W_MAKESPAN * makespanNorm +
                            W_ENERGY * energyNorm +
                            W_DELAY * delayNorm;

            if (score > bestScore) {
                bestScore = score;
                bestAlgorithm = m.getAlgorithm();
            }
        }

        return bestAlgorithm;
    }

    /**
     * Min-max normalizes value into [0, 1]. If min == max (all
     * candidates tied on this metric), returns 0.5 for everyone
     * so the metric contributes nothing to the ranking instead of
     * dividing by zero or silently favoring one side.
     */
    private double normalize(double value, double min, double max) {
        if (max - min < 1e-9) {
            return 0.5;
        }
        return (value - min) / (max - min);
    }
}