package com.mechalikh.pureedgesim.ai;

public class FeatureExtractorTest {

    public static void printFeatureVector(FeatureVector fv) {

        System.out.println("\n========== FEATURE VECTOR ==========");

        System.out.printf("Total Tasks             : %d%n",
                fv.getTotalTasks());

        System.out.printf("Average Task Length     : %.2f%n",
                fv.getAverageTaskLength());

        System.out.printf("Std Task Length         : %.2f%n",
                fv.getStdTaskLength());

        System.out.printf("Average Request Size    : %.2f%n",
                fv.getAverageRequestSize());

        System.out.printf("Average Output Size     : %.2f%n",
                fv.getAverageOutputSize());

        System.out.printf("Average Container Size  : %.2f%n",
                fv.getAverageContainerSize());

        System.out.printf("Average Max Latency     : %.2f%n",
                fv.getAverageMaxLatency());

        System.out.printf("Average Arrival Rate    : %.6f%n",
                fv.getAverageTaskArrivalRate());

        System.out.printf("Task Length CV          : %.6f%n",
                fv.getTaskLengthCV());

        System.out.printf("Task Type Diversity     : %.6f%n",
                fv.getTaskTypeDiversity());

        System.out.printf("Average MIPS            : %.2f%n",
                fv.getAverageMips());

        System.out.printf("Total MIPS              : %.2f%n",
                fv.getTotalMips());

        System.out.printf("Average Available RAM   : %.2f%n",
                fv.getAverageAvailableRam());

        System.out.printf("Total Available RAM     : %.2f%n",
                fv.getTotalAvailableRam());

        System.out.printf("Average Storage         : %.2f%n",
                fv.getAverageAvailableStorage());

        System.out.printf("Total Storage           : %.2f%n",
                fv.getTotalAvailableStorage());

        System.out.printf("Edge Datacenters        : %d%n",
                fv.getEdgeNodeCount());

        System.out.printf("Cloud Nodes             : %d%n",
                fv.getCloudNodeCount());

        System.out.printf("Edge/Cloud Ratio        : %.4f%n",
                fv.getEdgeToCloudRatio());

        System.out.printf("Edge Devices            : %d%n",
                fv.getEdgeDeviceCount());

        System.out.printf("Compute-Capable Devices : %d%n",
                fv.getComputeCapableEdgeDeviceCount());

        System.out.printf("Tasks per Edge Device   : %.2f%n",
                fv.getTasksPerEdgeDevice());

        System.out.printf("Workload/Capacity Ratio : %.6f%n",
                fv.getWorkloadToCapacityRatio());

        System.out.println("====================================");
    }
}