package com.mechalikh.pureedgesim.ai;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import com.mechalikh.pureedgesim.datacentersmanager.ComputingNode;
import com.mechalikh.pureedgesim.scenariomanager.SimulationParameters;
import com.mechalikh.pureedgesim.taskgenerator.WorkloadTemplate;

public class FeatureExtractor {

    /**
     * Extracts pre-scheduling features from:
     *
     * 1. The workload template
     * 2. The initial computing infrastructure
     *
     * IMPORTANT:
     * No execution results, queue state, CPU utilization,
     * network delay, or finished tasks are used here.
     */
    public FeatureVector extractFeatures(
            WorkloadTemplate workloadTemplate,
            List<ComputingNode> nodes) {

        FeatureVector featureVector = new FeatureVector();

        List<WorkloadTemplate.TaskTemplate> tasks =
                workloadTemplate.getTasks();

        // =========================================================
        // 1. WORKLOAD FEATURES
        // =========================================================

        int totalTasks = tasks.size();
        featureVector.setTotalTasks(totalTasks);

        if (totalTasks > 0) {

            double totalLength = 0;
            double totalRequestSize = 0;
            double totalOutputSize = 0;
            double totalContainerSize = 0;
            double totalLatency = 0;

            double maxArrivalTime = 0;

            // Weighted-distance accumulators: weighting by task
            // length/data size (rather than a plain per-device
            // average) captures WHICH devices are carrying the
            // heavier/larger tasks, not just where devices sit on
            // average. This is what can actually vary between
            // repetitions of the same config, since task-to-device
            // assignment is randomized per repetition even when
            // device positions themselves are not.
            double lengthWeightedDistanceSum = 0;
            double dataSizeWeightedDistanceSum = 0;

            Set<String> taskTypes = new HashSet<>();

            for (WorkloadTemplate.TaskTemplate task : tasks) {

                totalLength += task.getLength();
                totalRequestSize += task.getRequestSize();
                totalOutputSize += task.getOutputSize();
                totalContainerSize += task.getContainerSize();
                totalLatency += task.getMaxLatency();

                lengthWeightedDistanceSum +=
                        task.getDistanceToNearestDatacenter() * task.getLength();

                dataSizeWeightedDistanceSum +=
                        task.getDistanceToNearestDatacenter() * task.getRequestSize();

                if (task.getTime() > maxArrivalTime) {
                    maxArrivalTime = task.getTime();
                }

                if (task.getType() != null) {
                    taskTypes.add(task.getType());
                }
            }

            double averageLength = totalLength / totalTasks;

            featureVector.setAverageTaskLength(averageLength);
            featureVector.setAverageRequestSize(totalRequestSize / totalTasks);
            featureVector.setAverageOutputSize(totalOutputSize / totalTasks);
            featureVector.setAverageContainerSize(totalContainerSize / totalTasks);
            featureVector.setAverageMaxLatency(totalLatency / totalTasks);

            if (totalLength > 0) {
                featureVector.setTaskLengthWeightedAverageDistance(
                        lengthWeightedDistanceSum / totalLength);
            } else {
                featureVector.setTaskLengthWeightedAverageDistance(0);
            }

            if (totalRequestSize > 0) {
                featureVector.setDataSizeWeightedAverageDistance(
                        dataSizeWeightedDistanceSum / totalRequestSize);
            } else {
                featureVector.setDataSizeWeightedAverageDistance(0);
            }

            if (maxArrivalTime > 0) {
                featureVector.setAverageTaskArrivalRate(totalTasks / maxArrivalTime);
            } else {
                featureVector.setAverageTaskArrivalRate(0);
            }

            double squaredDifference = 0;
            for (WorkloadTemplate.TaskTemplate task : tasks) {
                double difference = task.getLength() - averageLength;
                squaredDifference += difference * difference;
            }

            double variance = squaredDifference / totalTasks;
            double standardDeviation = Math.sqrt(variance);

            featureVector.setStdTaskLength(standardDeviation);

            if (averageLength > 0) {
                featureVector.setTaskLengthCV(standardDeviation / averageLength);
            } else {
                featureVector.setTaskLengthCV(0);
            }

            featureVector.setTaskTypeDiversity(
                    (double) taskTypes.size() / totalTasks);
        }

        // =========================================================
        // 2. INFRASTRUCTURE FEATURES
        // =========================================================
        //
        // `nodes` contains BOTH the fixed compute-infrastructure tier
        // (edge datacenters + cloud, from edge_datacenters.xml / the
        // cloud xml file — these do NOT scale with devicesCount) AND
        // the edge/mobile device population (from edge_devices.xml —
        // THIS is what the scenario sweep actually varies, 50-90+
        // devices). The two must be counted separately or the device
        // population signal is invisible to the model.

        double totalMips = 0;
        double totalRam = 0;
        double totalStorage = 0;

        int edgeDatacenterCount = 0;
        int cloudNodeCount = 0;
        int edgeDeviceCount = 0;
        int computeCapableEdgeDeviceCount = 0;

        // Kept alongside the counts above so we can compute
        // device-to-datacenter physical proximity below - this is
        // the "device placement" information that's genuinely random
        // per simulation run but wasn't visible to the model before.
        List<ComputingNode> edgeDatacenters = new ArrayList<>();
        List<ComputingNode> generatingEdgeDevices = new ArrayList<>();

        for (ComputingNode node : nodes) {

            totalMips += node.getTotalMipsCapacity();
            totalRam += node.getAvailableRam();
            totalStorage += node.getAvailableStorage();

            if (node.getType() == SimulationParameters.TYPES.EDGE_DATACENTER) {

                edgeDatacenterCount++;
                edgeDatacenters.add(node);

            } else if (node.getType() == SimulationParameters.TYPES.CLOUD) {

                cloudNodeCount++;

            } else {
                // Anything that isn't an edge datacenter or cloud node
                // is an edge/mobile device from edge_devices.xml
                // (smartphones, laptops, sensors, etc.). Counting via
                // "else" avoids depending on the exact enum constant
                // name for this type — verify against your
                // SimulationParameters.TYPES enum and swap in an
                // explicit check if you'd rather be strict about it.
                edgeDeviceCount++;

                if (node.getTotalMipsCapacity() > 0) {
                    // Distinguishes compute-capable devices (phones,
                    // laptops) from pure sensors with 0 mips/cores,
                    // which some of your device types in
                    // edge_devices.xml explicitly are.
                    computeCapableEdgeDeviceCount++;
                }

                if (node.isGeneratingTasks()) {
                    generatingEdgeDevices.add(node);
                }
            }
        }

        if (!nodes.isEmpty()) {
            featureVector.setAverageMips(totalMips / nodes.size());
            featureVector.setAverageAvailableRam(totalRam / nodes.size());
            featureVector.setAverageAvailableStorage(totalStorage / nodes.size());
        }

        featureVector.setTotalMips(totalMips);
        featureVector.setTotalAvailableRam(totalRam);
        featureVector.setTotalAvailableStorage(totalStorage);

        featureVector.setEdgeNodeCount(edgeDatacenterCount);
        featureVector.setCloudNodeCount(cloudNodeCount);

        // NEW: the population that actually scales with your scenario sweep
        featureVector.setEdgeDeviceCount(edgeDeviceCount);
        featureVector.setComputeCapableEdgeDeviceCount(computeCapableEdgeDeviceCount);

        // =========================================================
        // 3. EDGE / CLOUD RATIO (compute infrastructure tier only)
        // =========================================================

        if (cloudNodeCount > 0) {
            featureVector.setEdgeToCloudRatio(
                    (double) edgeDatacenterCount / cloudNodeCount);
        } else {
            featureVector.setEdgeToCloudRatio(edgeDatacenterCount);
        }

        // =========================================================
        // 4. WORKLOAD / RESOURCE PRESSURE
        // =========================================================
        //
        // Replaced: tasksPerEdgeNode used to divide by the constant
        // datacenter count (always ~5), making it a near-linear
        // rescaling of totalTasks. tasksPerEdgeDevice divides by the
        // thing that actually varies.

        if (edgeDeviceCount > 0) {
            featureVector.setTasksPerEdgeDevice(
                    (double) totalTasks / edgeDeviceCount);
        } else {
            featureVector.setTasksPerEdgeDevice(0);
        }

        if (totalMips > 0) {
            featureVector.setWorkloadToCapacityRatio(
                    totalTasks / totalMips);
        } else {
            featureVector.setWorkloadToCapacityRatio(0);
        }

        // =========================================================
        // 5. DEVICE PLACEMENT / NETWORK PROXIMITY
        // =========================================================
        //
        // Physical device positions (and therefore distances) are
        // re-randomized on every simulation run, independent of the
        // workload template. This is real, run-to-run variation that
        // can affect scheduling outcomes but was previously invisible
        // to the feature vector - likely a meaningful contributor to
        // the same-features-different-label pattern seen in the data.
        //
        // For each task-generating device, distance to its NEAREST
        // edge datacenter is computed (matching the same physical
        // proximity concept Orchestrator.sameLocation() already uses
        // for offloading eligibility), then averaged/spread across
        // all generating devices in this scenario.

        if (!generatingEdgeDevices.isEmpty() && !edgeDatacenters.isEmpty()) {

            List<Double> nearestDistances = new ArrayList<>();

            for (ComputingNode device : generatingEdgeDevices) {

                double nearest = Double.MAX_VALUE;

                for (ComputingNode datacenter : edgeDatacenters) {

                    double distance =
                            device.getMobilityModel().distanceTo(datacenter);

                    if (distance < nearest) {
                        nearest = distance;
                    }
                }

                nearestDistances.add(nearest);
            }

            double sum = 0;
            for (double d : nearestDistances) {
                sum += d;
            }
            double average = sum / nearestDistances.size();

            double squaredDiffSum = 0;
            for (double d : nearestDistances) {
                squaredDiffSum += (d - average) * (d - average);
            }
            double stdDev = Math.sqrt(squaredDiffSum / nearestDistances.size());

            featureVector.setAverageDistanceToNearestEdgeDatacenter(average);
            featureVector.setStdDistanceToNearestEdgeDatacenter(stdDev);

        } else {
            featureVector.setAverageDistanceToNearestEdgeDatacenter(0);
            featureVector.setStdDistanceToNearestEdgeDatacenter(0);
        }

        return featureVector;
    }
}