package com.mechalikh.pureedgesim.ai;

public class DatasetGenerationManager {

    private final AdaptiveDatasetBuilder datasetBuilder;

    public DatasetGenerationManager() {
        datasetBuilder = new AdaptiveDatasetBuilder();
    }

    public void saveTrainingSample(FeatureVector featureVector,
                                   String bestScheduler) {

        datasetBuilder.appendSample(featureVector, bestScheduler);
    }
}