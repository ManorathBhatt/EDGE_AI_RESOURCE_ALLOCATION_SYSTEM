package com.mechalikh.pureedgesim.taskgenerator;

import java.util.ArrayList;
import java.util.List;

public class WorkloadTemplate {

    private final int deviceCount;
    private final List<TaskTemplate> tasks;

    public WorkloadTemplate(int deviceCount) {
        this.deviceCount = deviceCount;
        this.tasks = new ArrayList<>();
    }

    public int getDeviceCount() {
        return deviceCount;
    }

    public List<TaskTemplate> getTasks() {
        return tasks;
    }

    public void addTask(TaskTemplate task) {
        tasks.add(task);
    }

    public static class TaskTemplate {

        private final int deviceIndex;
        private final int applicationId;
        private final String type;
        private final long requestSize;
        private final long outputSize;
        private final long containerSize;
        private final double maxLatency;
        private final long length;
        private final double time;

        // Physical distance from this task's generating device to the
        // nearest edge datacenter, computed once when the device's
        // position and the datacenters' positions are known (at
        // workload-template creation time). Baked in here rather than
        // computed later in FeatureExtractor because that's the only
        // place the task->device mapping actually exists.
        private final double distanceToNearestDatacenter;

        public TaskTemplate(
                int deviceIndex,
                int applicationId,
                String type,
                long requestSize,
                long outputSize,
                long containerSize,
                double maxLatency,
                long length,
                double time,
                double distanceToNearestDatacenter) {

            this.deviceIndex = deviceIndex;
            this.applicationId = applicationId;
            this.type = type;
            this.requestSize = requestSize;
            this.outputSize = outputSize;
            this.containerSize = containerSize;
            this.maxLatency = maxLatency;
            this.length = length;
            this.time = time;
            this.distanceToNearestDatacenter = distanceToNearestDatacenter;
        }

        public int getDeviceIndex() {
            return deviceIndex;
        }

        public int getApplicationId() {
            return applicationId;
        }

        public String getType() {
            return type;
        }

        public long getRequestSize() {
            return requestSize;
        }

        public long getOutputSize() {
            return outputSize;
        }

        public long getContainerSize() {
            return containerSize;
        }

        public double getMaxLatency() {
            return maxLatency;
        }

        public long getLength() {
            return length;
        }

        public double getTime() {
            return time;
        }

        public double getDistanceToNearestDatacenter() {
            return distanceToNearestDatacenter;
        }
    }
}