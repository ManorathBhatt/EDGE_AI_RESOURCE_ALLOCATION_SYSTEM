package com.mechalikh.pureedgesim.taskorchestrator;

import org.jgrapht.GraphPath;
import com.mechalikh.pureedgesim.network.NetworkLink;
import com.mechalikh.pureedgesim.scenariomanager.SimulationParameters.TYPES;
import com.mechalikh.pureedgesim.datacentersmanager.ComputingNode;
import com.mechalikh.pureedgesim.scenariomanager.SimulationParameters;
import com.mechalikh.pureedgesim.simulationmanager.SimulationManager;
import com.mechalikh.pureedgesim.taskgenerator.Task;

public class AIResourceOrchestrator extends DefaultOrchestrator {

    private DatasetGenerator datasetGenerator;

    public AIResourceOrchestrator(SimulationManager simulationManager) {
        super(simulationManager);
        datasetGenerator = new DatasetGenerator();
    }

    @Override
    protected int findComputingNode(String[] architecture, Task task) {

        int eligibleEdgeNodes = 0;
        int eligibleCloudNodes = 0;

        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            if (offloadingIsPossible(task, node, architecture)) {

                if (node.getType() == SimulationParameters.TYPES.EDGE_DATACENTER) {
                    eligibleEdgeNodes++;
                }

                if (node.getType() == SimulationParameters.TYPES.CLOUD) {
                    eligibleCloudNodes++;
                }
            }
        }

        System.out.println(
                "DIAGNOSTIC | Task=" + task.getId()
                        + " | Algorithm=" + algorithmName
                        + " | Eligible Edge Nodes=" + eligibleEdgeNodes
                        + " | Eligible Cloud Nodes=" + eligibleCloudNodes
        );

        switch (algorithmName) {

            case "FCFS":
                return fcfs(architecture, task);

            case "PRIORITY":
                return priority(architecture, task);

            case "MIN_MIN":
                return minMin(architecture, task);

            case "ROUND_ROBIN":
                return roundRobinReachable(architecture, task);

            case "RANDOM_FOREST":
                return randomForest(architecture, task);

            default:
                return super.findComputingNode(architecture, task);
        }
    }

    private boolean isReachableEdgeNode(Task task, ComputingNode node) {

        if (node.getType() != TYPES.EDGE_DATACENTER)
            return false;

        if (node.isDead())
            return false;

        try {
            ComputingNode source = task.getEdgeDevice()
                    .getCurrentLink(ComputingNode.LinkOrientation.UP_LINK)
                    .getDst();

            long id = simulationManager
                    .getDataCentersManager()
                    .getTopology()
                    .getUniqueId(source.getId(), node.getId());

            GraphPath<ComputingNode, NetworkLink> path =
                    simulationManager
                            .getDataCentersManager()
                            .getTopology()
                            .getPathsMap()
                            .get(id);

            return path != null;

        } catch (Exception e) {
            return false;
        }
    }

    private int fcfs(String[] architecture, Task task) {

        System.out.println("Total Nodes = " + nodeList.size());

        // -------- Edge First --------
        //
        // BUGFIX: the original code returned the FIRST reachable edge
        // node in nodeList order, for every task. Since nodeList order
        // never changes between tasks, that meant every eligible task
        // in the whole scenario was funneled onto the SAME single edge
        // node, which queued up, blew latency deadlines, and made
        // FCFS's success rate collapse (it could then never win under
        // AlgorithmEvaluator, since success rate is ranked first).
        //
        // FCFS should still process tasks in arrival order (that part
        // was never broken - task order is controlled elsewhere), but
        // when choosing WHICH reachable edge node to use for this task,
        // it must consider current load, the same way roundRobinReachable()
        // already does. So: among all reachable edge nodes, pick the one
        // with the smallest historyMap count (least busy), breaking ties
        // by node order for reproducibility.
        int bestEdgeNode = -1;
        int lowestLoad = Integer.MAX_VALUE;

        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            if (node.getType() != SimulationParameters.TYPES.EDGE_DATACENTER)
                continue;

            if (!isReachableEdgeNode(task, node))
                continue;

            System.out.println("EDGE Node "
                    + node.getId()
                    + " | MIPS = "
                    + node.getTotalMipsCapacity()
                    + " | Queue = "
                    + historyMap.get(i));

            if (historyMap.get(i) < lowestLoad) {
                lowestLoad = historyMap.get(i);
                bestEdgeNode = i;
            }
        }

        if (bestEdgeNode != -1) {

            historyMap.put(bestEdgeNode, historyMap.get(bestEdgeNode) + 1);

            System.out.println("FCFS (EDGE) -> Task "
                    + task.getId()
                    + " assigned to Node "
                    + nodeList.get(bestEdgeNode).getId());

            return bestEdgeNode;
        }

        // -------- Cloud Fallback --------
        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            if (node.getType() != SimulationParameters.TYPES.CLOUD)
                continue;

            if (offloadingIsPossible(task, node, architecture)) {

                historyMap.put(i, historyMap.get(i) + 1);

                System.out.println("FCFS (CLOUD) -> Task "
                        + task.getId()
                        + " assigned to Node "
                        + node.getId());

                return i;
            }
        }

        return -1;
    }

    private int priority(String[] architecture, Task task) {


        int bestNode = -1;
        double bestScore = -1;

        System.out.println("----- PRIORITY Scheduling -----");

        // ==========================
        // STEP 1 : Find the best eligible Edge node
        // ==========================
        //
        // BUGFIX: the original code always picked the single
        // highest-MIPS reachable edge node, for every task, with
        // no regard for that node's current queue. Since node MIPS
        // never changes during a scenario, that meant ALL eligible
        // tasks in the whole scenario were funneled onto the SAME
        // one node - it just happened to be the fastest one, so the
        // damage was less severe than FCFS's arbitrary hotspot, but
        // the effect was the same: queueing built up, tasks blew
        // their latency deadline, and PRIORITY's success rate
        // stayed far below MIN_MIN/ROUND_ROBIN (which both already
        // consult historyMap before picking a node).
        //
        // PRIORITY should still favor faster nodes - that is its
        // whole point - but a fast node that is already backlogged
        // is not actually the best choice for THIS task. So score
        // each reachable edge node by its MIPS discounted by its
        // current queue depth (historyMap), and take the best score.
        // A node with 0 queued tasks keeps its full MIPS score; a
        // node with a growing queue is progressively deprioritized,
        // which spreads load across the fast nodes instead of only
        // ever using the single fastest one.
        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            if (node.getType() != SimulationParameters.TYPES.EDGE_DATACENTER)
                continue;

            if (!isReachableEdgeNode(task, node))
                continue;

            double score =
                    node.getTotalMipsCapacity() / (double) (historyMap.get(i) + 1);

            System.out.println(
                    "EDGE Node "
                            + node.getId()
                            + " | MIPS = "
                            + node.getTotalMipsCapacity()
                            + " | Queue = "
                            + historyMap.get(i)
                            + " | Score = "
                            + score);

            if (score > bestScore) {

                bestScore = score;
                bestNode = i;
            }
        }

        // ==========================
        // STEP 2 : If an Edge node is found
        // ==========================
        if (bestNode != -1) {

            historyMap.put(bestNode, historyMap.get(bestNode) + 1);

            System.out.println(
                    "PRIORITY -> Task "
                            + task.getId()
                            + " assigned to Edge Node "
                            + nodeList.get(bestNode).getId());

            return bestNode;
        }

        // ==========================
        // STEP 3 : Cloud Fallback
        // ==========================
        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            if (node.getType() != SimulationParameters.TYPES.CLOUD)
                continue;

            if (offloadingIsPossible(task, node, architecture)) {

                historyMap.put(i, historyMap.get(i) + 1);

                System.out.println(
                        "PRIORITY -> Task "
                                + task.getId()
                                + " assigned to Cloud Node "
                                + node.getId());

                return i;
            }
        }

        return -1;

    }

    private int minMin(String[] architecture, Task task) {

        int bestNode = -1;
        double minimumCompletionTime = Double.MAX_VALUE;

        System.out.println("\n========== MIN-MIN Scheduling ==========");
        System.out.println("Task ID : " + task.getId());
        System.out.println("Task Length : " + task.getLength());

        // -----------------------------------------------------
        // Search all eligible Edge nodes
        // -----------------------------------------------------
        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            // Only Edge Datacenters
            if (node.getType() != SimulationParameters.TYPES.EDGE_DATACENTER)
                continue;

            // Skip unavailable nodes
            if (!isReachableEdgeNode(task, node))
                continue;

            // Estimated execution time
            double executionTime =
                    task.getLength() / node.getTotalMipsCapacity();

            // Estimated waiting time
            double waitingTime =
                    historyMap.get(i) * executionTime;

            // Estimated completion time
            double completionTime =
                    waitingTime + executionTime;

            System.out.println(
                    "Edge Node "
                            + node.getId()
                            + " | MIPS="
                            + node.getTotalMipsCapacity()
                            + " | Queue="
                            + historyMap.get(i)
                            + " | Execution="
                            + executionTime
                            + " | Waiting="
                            + waitingTime
                            + " | Completion="
                            + completionTime);

            if (completionTime < minimumCompletionTime) {

                minimumCompletionTime = completionTime;
                bestNode = i;
            }
        }

        // -----------------------------------------------------
        // Best Edge node found
        // -----------------------------------------------------
        if (bestNode != -1) {

            historyMap.put(bestNode,
                    historyMap.get(bestNode) + 1);

            System.out.println(
                    "MIN-MIN Selected Edge Node : "
                            + nodeList.get(bestNode).getId());

            datasetGenerator.saveTask(
                    task,
                    nodeList,
                    historyMap,
                    nodeList.get(bestNode)
            );

            return bestNode;
        }

        // -----------------------------------------------------
        // Cloud fallback
        // -----------------------------------------------------
        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            if (node.getType() != SimulationParameters.TYPES.CLOUD)
                continue;

            if (!offloadingIsPossible(task, node, architecture))
                continue;

            historyMap.put(i,
                    historyMap.get(i) + 1);

            System.out.println(
                    "MIN-MIN -> Cloud Node "
                            + node.getId());

            return i;
        }

        System.out.println("No suitable node found.");

        return -1;
    }

    private int roundRobinReachable(String[] architecture, Task task) {

        int selected = -1;
        int minTasksCount = -1;

        System.out.println(
                "----- ROUND ROBIN (REACHABLE) -----"
        );

        for (int i = 0; i < nodeList.size(); i++) {

            ComputingNode node = nodeList.get(i);

            boolean eligible =
                    (node.getType() == SimulationParameters.TYPES.EDGE_DATACENTER
                            && isReachableEdgeNode(task, node))
                            ||
                            (node.getType() == SimulationParameters.TYPES.CLOUD
                                    && offloadingIsPossible(task, node, architecture));

            if (eligible) {

                System.out.println(
                        "RR Candidate -> Node "
                                + node.getId()
                                + " | Type=" + node.getType()
                                + " | Queue=" + historyMap.get(i)
                );

                if (minTasksCount == -1
                        || minTasksCount > historyMap.get(i)) {

                    minTasksCount = historyMap.get(i);
                    selected = i;
                }
            }
        }

        if (selected != -1) {

            historyMap.put(
                    selected,
                    minTasksCount + 1
            );

            System.out.println(
                    "ROUND_ROBIN SELECTED -> Node "
                            + nodeList.get(selected).getId()
                            + " | Queue Before="
                            + minTasksCount
            );

        } else {

            System.out.println(
                    "ROUND_ROBIN -> NO ELIGIBLE NODE"
            );
        }

        return selected;
    }

    private int randomForest(String[] architecture, Task task) {
        return super.findComputingNode(architecture, task);
    }
}