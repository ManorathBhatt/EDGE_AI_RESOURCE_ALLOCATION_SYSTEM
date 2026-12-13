package com.mechalikh.pureedgesim.ai;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;

public class AdaptiveDatasetBuilder {

    private static final String DATASET_PATH = "adaptive_dataset.csv";

    public AdaptiveDatasetBuilder() {
        createFreshDataset();
    }

    private void createFreshDataset() {

        File file = new File(DATASET_PATH);

        // IMPORTANT:
        // Delete the previous dataset so every new experiment
        // starts with a completely clean CSV.
        if (file.exists()) {
            if (!file.delete()) {
                System.err.println(
                        "Warning: Could not delete existing adaptive_dataset.csv"
                );
            }
        }

        try (FileWriter writer = new FileWriter(file)) {

            writer.write(
                    "architecture,"
                            + "totalTasks,"
                            + "averageTaskLength,"
                            + "stdTaskLength,"
                            + "averageRequestSize,"
                            + "averageOutputSize,"
                            + "averageContainerSize,"
                            + "averageMaxLatency,"
                            + "averageTaskArrivalRate,"
                            + "taskLengthCV,"
                            + "taskTypeDiversity,"
                            + "averageMips,"
                            + "totalMips,"
                            + "averageAvailableRam,"
                            + "totalAvailableRam,"
                            + "averageAvailableStorage,"
                            + "totalAvailableStorage,"
                            + "edgeNodeCount,"
                            + "cloudNodeCount,"
                            + "edgeToCloudRatio,"
                            + "edgeDeviceCount,"
                            + "computeCapableEdgeDeviceCount,"
                            + "tasksPerEdgeDevice,"
                            + "workloadToCapacityRatio,"
                            + "averageDistanceToNearestEdgeDatacenter,"
                            + "stdDistanceToNearestEdgeDatacenter,"
                            + "taskLengthWeightedAverageDistance,"
                            + "dataSizeWeightedAverageDistance,"
                            + "bestScheduler\n"
            );

        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    public void appendSample(
            FeatureVector featureVector,
            String bestScheduler) {

        try (FileWriter writer =
                     new FileWriter(DATASET_PATH, true)) {

            writer.write(
                    featureVector.getArchitecture() + "," +
                            featureVector.getTotalTasks() + "," +
                            featureVector.getAverageTaskLength() + "," +
                            featureVector.getStdTaskLength() + "," +
                            featureVector.getAverageRequestSize() + "," +
                            featureVector.getAverageOutputSize() + "," +
                            featureVector.getAverageContainerSize() + "," +
                            featureVector.getAverageMaxLatency() + "," +
                            featureVector.getAverageTaskArrivalRate() + "," +
                            featureVector.getTaskLengthCV() + "," +
                            featureVector.getTaskTypeDiversity() + "," +
                            featureVector.getAverageMips() + "," +
                            featureVector.getTotalMips() + "," +
                            featureVector.getAverageAvailableRam() + "," +
                            featureVector.getTotalAvailableRam() + "," +
                            featureVector.getAverageAvailableStorage() + "," +
                            featureVector.getTotalAvailableStorage() + "," +
                            featureVector.getEdgeNodeCount() + "," +
                            featureVector.getCloudNodeCount() + "," +
                            featureVector.getEdgeToCloudRatio() + "," +
                            featureVector.getEdgeDeviceCount() + "," +
                            featureVector.getComputeCapableEdgeDeviceCount() + "," +
                            featureVector.getTasksPerEdgeDevice() + "," +
                            featureVector.getWorkloadToCapacityRatio() + "," +
                            featureVector.getAverageDistanceToNearestEdgeDatacenter() + "," +
                            featureVector.getStdDistanceToNearestEdgeDatacenter() + "," +
                            featureVector.getTaskLengthWeightedAverageDistance() + "," +
                            featureVector.getDataSizeWeightedAverageDistance() + "," +
                            bestScheduler + "\n"
            );

        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    public void close() {
        // Nothing to close because FileWriter is handled
        // automatically using try-with-resources.
    }
}