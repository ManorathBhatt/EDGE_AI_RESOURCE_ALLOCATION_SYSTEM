package com.mechalikh.pureedgesim.ai;

public class ScenarioMetrics {

    private String algorithm;

    private double makespan;

    private double averageDelay;

    private double energyConsumption;

    private double successRate;

    public ScenarioMetrics() {
    }

    public ScenarioMetrics(String algorithm,
                           double makespan,
                           double averageDelay,
                           double energyConsumption,
                           double successRate) {

        this.algorithm = algorithm;
        this.makespan = makespan;
        this.averageDelay = averageDelay;
        this.energyConsumption = energyConsumption;
        this.successRate = successRate;
    }

    public String getAlgorithm() {
        return algorithm;
    }

    public void setAlgorithm(String algorithm) {
        this.algorithm = algorithm;
    }

    public double getMakespan() {
        return makespan;
    }

    public void setMakespan(double makespan) {
        this.makespan = makespan;
    }

    public double getAverageDelay() {
        return averageDelay;
    }

    public void setAverageDelay(double averageDelay) {
        this.averageDelay = averageDelay;
    }

    public double getEnergyConsumption() {
        return energyConsumption;
    }

    public void setEnergyConsumption(double energyConsumption) {
        this.energyConsumption = energyConsumption;
    }

    public double getSuccessRate() {
        return successRate;
    }

    public void setSuccessRate(double successRate) {
        this.successRate = successRate;
    }

    @Override
    public String toString() {
        return "ScenarioMetrics{" +
                "algorithm='" + algorithm + '\'' +
                ", makespan=" + makespan +
                ", averageDelay=" + averageDelay +
                ", energyConsumption=" + energyConsumption +
                ", successRate=" + successRate +
                '}';
    }
}