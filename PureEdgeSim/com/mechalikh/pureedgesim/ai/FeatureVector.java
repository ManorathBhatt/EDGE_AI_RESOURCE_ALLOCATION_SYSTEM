package com.mechalikh.pureedgesim.ai;

public class FeatureVector {

    // =========================
    // Scenario identity
    // =========================

    // The orchestration architecture this scenario ran under
    // (EDGE_AND_CLOUD, CLOUD_ONLY, EDGE_ONLY, etc). Set by the
    // caller (SimulationThread) since FeatureExtractor itself has
    // no visibility into which architecture is active. Without
    // this, feature rows for the same workload/device-count are
    // identical across architectures even though the correct
    // bestScheduler can differ between them - this field is what
    // lets the model tell those scenarios apart.
    private String architecture;

    // =========================
    // Workload Features
    // =========================

    private int totalTasks;
    private double averageTaskLength;
    private double stdTaskLength;
    private double averageRequestSize;
    private double averageOutputSize;
    private double averageContainerSize;
    private double averageMaxLatency;
    private double averageTaskArrivalRate;
    private double taskLengthCV;
    private double taskTypeDiversity;

    // =========================
    // Infrastructure Features
    // =========================

    private double averageMips;
    private double totalMips;
    private double averageAvailableRam;
    private double totalAvailableRam;
    private double averageAvailableStorage;
    private double totalAvailableStorage;

    // Fixed compute-infrastructure tier (edge datacenters + cloud).
    // These do NOT scale with devicesCount in this project's setup.
    private int edgeNodeCount;
    private int cloudNodeCount;
    private double edgeToCloudRatio;

    // NEW: the edge/mobile device population (edge_devices.xml),
    // which IS what the scenario sweep (devicesCount) actually varies.
    private int edgeDeviceCount;
    private int computeCapableEdgeDeviceCount;

    // =========================
    // Workload / Resource Pressure
    // =========================

    // Replaces the old tasksPerEdgeNode (totalTasks / constant
    // datacenter count, which was ~linear in totalTasks alone).
    private double tasksPerEdgeDevice;

    // NEW: workload volume relative to total compute capacity —
    // a more direct "resource pressure" signal than task count alone.
    private double workloadToCapacityRatio;

    // NEW: physical proximity of task-generating devices to the
    // nearest edge datacenter. Captures device-placement randomness
    // that varies per simulation run but was previously invisible to
    // the feature set.
    private double averageDistanceToNearestEdgeDatacenter;
    private double stdDistanceToNearestEdgeDatacenter;

    // NEW: task-length-weighted and data-size-weighted average
    // distance. Unlike the plain population averages above, these
    // change between repetitions of the same config because they
    // capture WHICH devices carry the heavier/larger tasks, not just
    // the population's average position.
    private double taskLengthWeightedAverageDistance;
    private double dataSizeWeightedAverageDistance;

    // =========================
    // Getters and Setters
    // =========================

    public String getArchitecture() {
        return architecture;
    }

    public void setArchitecture(String architecture) {
        this.architecture = architecture;
    }

    public int getTotalTasks() {
        return totalTasks;
    }

    public void setTotalTasks(int totalTasks) {
        this.totalTasks = totalTasks;
    }

    public double getAverageTaskLength() {
        return averageTaskLength;
    }

    public void setAverageTaskLength(double averageTaskLength) {
        this.averageTaskLength = averageTaskLength;
    }

    public double getStdTaskLength() {
        return stdTaskLength;
    }

    public void setStdTaskLength(double stdTaskLength) {
        this.stdTaskLength = stdTaskLength;
    }

    public double getAverageRequestSize() {
        return averageRequestSize;
    }

    public void setAverageRequestSize(double averageRequestSize) {
        this.averageRequestSize = averageRequestSize;
    }

    public double getAverageOutputSize() {
        return averageOutputSize;
    }

    public void setAverageOutputSize(double averageOutputSize) {
        this.averageOutputSize = averageOutputSize;
    }

    public double getAverageContainerSize() {
        return averageContainerSize;
    }

    public void setAverageContainerSize(double averageContainerSize) {
        this.averageContainerSize = averageContainerSize;
    }

    public double getAverageMaxLatency() {
        return averageMaxLatency;
    }

    public void setAverageMaxLatency(double averageMaxLatency) {
        this.averageMaxLatency = averageMaxLatency;
    }

    public double getAverageTaskArrivalRate() {
        return averageTaskArrivalRate;
    }

    public void setAverageTaskArrivalRate(double averageTaskArrivalRate) {
        this.averageTaskArrivalRate = averageTaskArrivalRate;
    }

    public double getTaskLengthCV() {
        return taskLengthCV;
    }

    public void setTaskLengthCV(double taskLengthCV) {
        this.taskLengthCV = taskLengthCV;
    }

    public double getTaskTypeDiversity() {
        return taskTypeDiversity;
    }

    public void setTaskTypeDiversity(double taskTypeDiversity) {
        this.taskTypeDiversity = taskTypeDiversity;
    }

    public double getAverageMips() {
        return averageMips;
    }

    public void setAverageMips(double averageMips) {
        this.averageMips = averageMips;
    }

    public double getTotalMips() {
        return totalMips;
    }

    public void setTotalMips(double totalMips) {
        this.totalMips = totalMips;
    }

    public double getAverageAvailableRam() {
        return averageAvailableRam;
    }

    public void setAverageAvailableRam(double averageAvailableRam) {
        this.averageAvailableRam = averageAvailableRam;
    }

    public double getTotalAvailableRam() {
        return totalAvailableRam;
    }

    public void setTotalAvailableRam(double totalAvailableRam) {
        this.totalAvailableRam = totalAvailableRam;
    }

    public double getAverageAvailableStorage() {
        return averageAvailableStorage;
    }

    public void setAverageAvailableStorage(double averageAvailableStorage) {
        this.averageAvailableStorage = averageAvailableStorage;
    }

    public double getTotalAvailableStorage() {
        return totalAvailableStorage;
    }

    public void setTotalAvailableStorage(double totalAvailableStorage) {
        this.totalAvailableStorage = totalAvailableStorage;
    }

    public int getEdgeNodeCount() {
        return edgeNodeCount;
    }

    public void setEdgeNodeCount(int edgeNodeCount) {
        this.edgeNodeCount = edgeNodeCount;
    }

    public int getCloudNodeCount() {
        return cloudNodeCount;
    }

    public void setCloudNodeCount(int cloudNodeCount) {
        this.cloudNodeCount = cloudNodeCount;
    }

    public double getEdgeToCloudRatio() {
        return edgeToCloudRatio;
    }

    public void setEdgeToCloudRatio(double edgeToCloudRatio) {
        this.edgeToCloudRatio = edgeToCloudRatio;
    }

    public int getEdgeDeviceCount() {
        return edgeDeviceCount;
    }

    public void setEdgeDeviceCount(int edgeDeviceCount) {
        this.edgeDeviceCount = edgeDeviceCount;
    }

    public int getComputeCapableEdgeDeviceCount() {
        return computeCapableEdgeDeviceCount;
    }

    public void setComputeCapableEdgeDeviceCount(int computeCapableEdgeDeviceCount) {
        this.computeCapableEdgeDeviceCount = computeCapableEdgeDeviceCount;
    }

    public double getTasksPerEdgeDevice() {
        return tasksPerEdgeDevice;
    }

    public void setTasksPerEdgeDevice(double tasksPerEdgeDevice) {
        this.tasksPerEdgeDevice = tasksPerEdgeDevice;
    }

    public double getWorkloadToCapacityRatio() {
        return workloadToCapacityRatio;
    }

    public void setWorkloadToCapacityRatio(double workloadToCapacityRatio) {
        this.workloadToCapacityRatio = workloadToCapacityRatio;
    }

    public double getAverageDistanceToNearestEdgeDatacenter() {
        return averageDistanceToNearestEdgeDatacenter;
    }

    public void setAverageDistanceToNearestEdgeDatacenter(double averageDistanceToNearestEdgeDatacenter) {
        this.averageDistanceToNearestEdgeDatacenter = averageDistanceToNearestEdgeDatacenter;
    }

    public double getStdDistanceToNearestEdgeDatacenter() {
        return stdDistanceToNearestEdgeDatacenter;
    }

    public void setStdDistanceToNearestEdgeDatacenter(double stdDistanceToNearestEdgeDatacenter) {
        this.stdDistanceToNearestEdgeDatacenter = stdDistanceToNearestEdgeDatacenter;
    }

    public double getTaskLengthWeightedAverageDistance() {
        return taskLengthWeightedAverageDistance;
    }

    public void setTaskLengthWeightedAverageDistance(double taskLengthWeightedAverageDistance) {
        this.taskLengthWeightedAverageDistance = taskLengthWeightedAverageDistance;
    }

    public double getDataSizeWeightedAverageDistance() {
        return dataSizeWeightedAverageDistance;
    }

    public void setDataSizeWeightedAverageDistance(double dataSizeWeightedAverageDistance) {
        this.dataSizeWeightedAverageDistance = dataSizeWeightedAverageDistance;
    }

    @Override
    public String toString() {
        return "FeatureVector{" +
                "architecture='" + architecture + '\'' +
                ", totalTasks=" + totalTasks +
                ", averageTaskLength=" + averageTaskLength +
                ", stdTaskLength=" + stdTaskLength +
                ", averageRequestSize=" + averageRequestSize +
                ", averageOutputSize=" + averageOutputSize +
                ", averageContainerSize=" + averageContainerSize +
                ", averageMaxLatency=" + averageMaxLatency +
                ", averageTaskArrivalRate=" + averageTaskArrivalRate +
                ", taskLengthCV=" + taskLengthCV +
                ", taskTypeDiversity=" + taskTypeDiversity +
                ", averageMips=" + averageMips +
                ", totalMips=" + totalMips +
                ", averageAvailableRam=" + averageAvailableRam +
                ", totalAvailableRam=" + totalAvailableRam +
                ", averageAvailableStorage=" + averageAvailableStorage +
                ", totalAvailableStorage=" + totalAvailableStorage +
                ", edgeNodeCount=" + edgeNodeCount +
                ", cloudNodeCount=" + cloudNodeCount +
                ", edgeToCloudRatio=" + edgeToCloudRatio +
                ", edgeDeviceCount=" + edgeDeviceCount +
                ", computeCapableEdgeDeviceCount=" + computeCapableEdgeDeviceCount +
                ", tasksPerEdgeDevice=" + tasksPerEdgeDevice +
                ", workloadToCapacityRatio=" + workloadToCapacityRatio +
                ", averageDistanceToNearestEdgeDatacenter=" + averageDistanceToNearestEdgeDatacenter +
                ", stdDistanceToNearestEdgeDatacenter=" + stdDistanceToNearestEdgeDatacenter +
                ", taskLengthWeightedAverageDistance=" + taskLengthWeightedAverageDistance +
                ", dataSizeWeightedAverageDistance=" + dataSizeWeightedAverageDistance +
                '}';
    }
}