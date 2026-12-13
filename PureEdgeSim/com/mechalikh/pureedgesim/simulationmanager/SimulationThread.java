/**
 * PureEdgeSim:  A Simulation Framework for Performance Evaluation of Cloud, Edge and Mist Computing Environments
 * <p>
 * This file is part of PureEdgeSim Project.
 * <p>
 * PureEdgeSim is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * <p>
 * PureEdgeSim is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * <p>
 * You should have received a copy of the GNU General Public License
 * along with PureEdgeSim. If not, see <http://www.gnu.org/licenses/>.
 *
 * @author Charafeddine Mechalikh
 **/
package com.mechalikh.pureedgesim.simulationmanager;

import java.lang.reflect.Constructor;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.List;
import java.util.HashMap;
import java.util.Map;

import com.mechalikh.pureedgesim.ai.AlgorithmEvaluator;
import com.mechalikh.pureedgesim.ai.DatasetGenerationManager;
import com.mechalikh.pureedgesim.ai.FeatureVector;
import com.mechalikh.pureedgesim.ai.ScenarioMetrics;
import com.mechalikh.pureedgesim.ai.FeatureExtractor;
import com.mechalikh.pureedgesim.ai.FeatureExtractorTest;
import com.mechalikh.pureedgesim.simulationmanager.DefaultSimulationManager;

import com.mechalikh.pureedgesim.taskgenerator.DefaultTaskGenerator;
import com.mechalikh.pureedgesim.taskgenerator.DefaultTaskGenerator.WorkloadProfile;
import com.mechalikh.pureedgesim.taskgenerator.WorkloadTemplate;

import com.mechalikh.pureedgesim.datacentersmanager.DataCentersManager;
import com.mechalikh.pureedgesim.scenariomanager.Scenario;
import com.mechalikh.pureedgesim.scenariomanager.SimulationParameters;
import com.mechalikh.pureedgesim.simulationengine.FutureQueue;
import com.mechalikh.pureedgesim.simulationengine.PureEdgeSim;
import com.mechalikh.pureedgesim.taskgenerator.Task;
import com.mechalikh.pureedgesim.taskgenerator.TaskGenerator;

/**
 * The {@code SimulationThread} class allows to run parallel simulations.
 * <p>
 * When parallelism is enabled in the {@code simulation_parameters.propoerties}
 * file (i.e. {@code parallel_simulation = true}), the simulations will be
 * distributed among the available CPU cores and instances of this class will be
 * created, where each of them handles a part of the simulations. These
 * instances are then run in parallel to reduce simulation time.
 * <p>
 * In the opposite case, i.e. sequential simulation, only one instance will be
 * created and will be responsible for all simulations.
 * <p>
 * This distribution takes place in
 * {@link Simulation#launchParallelSimulations() launchParallelSimulations()}.
 * Once done, the {@link #startSimulation()} method is called to initialize the
 * different modules and then launch the discrete event simulation.
 *
 * @see #startSimulation()
 * @see com.mechalikh.pureedgesim.simulationmanager.Simulation#launchParallelSimulations()
 * @see com.mechalikh.pureedgesim.simulationengine.PureEdgeSim#start()
 *
 * @author Charafeddine Mechalikh
 * @since PureEdgeSim 4.2
 */
public class SimulationThread {

    /**
     * The iteration/scenario from which loop will start.
     */
    protected int fromIteration;

    /**
     * The iteration step.
     */
    protected int step;

    /**
     * PureEdgeSim simulation object.
     */
    protected Simulation simulation;

    protected WorkloadTemplate workloadTemplate;

    protected Map<String, WorkloadTemplate> workloadTemplates =
            new HashMap<>();

    protected Map<String, Map<String, ScenarioMetrics>> schedulerResults =
            new HashMap<>();

    protected Map<String, FeatureVector> workloadFeatures =
            new HashMap<>();

    protected AlgorithmEvaluator algorithmEvaluator =
            new AlgorithmEvaluator();

    protected WorkloadProfile getWorkloadProfile(int workloadIndex) {

        WorkloadProfile[] profiles = {
                WorkloadProfile.LIGHT,
                WorkloadProfile.HEAVY,
                WorkloadProfile.COMPUTE_INTENSIVE,
                WorkloadProfile.DATA_INTENSIVE,
                WorkloadProfile.LATENCY_SENSITIVE,
                WorkloadProfile.BURSTY,
                WorkloadProfile.RESOURCE_CONSTRAINED,
                WorkloadProfile.MIXED
        };

        return profiles[workloadIndex % profiles.length];
    }

    protected DatasetGenerationManager datasetGenerationManager =
            new DatasetGenerationManager();

    /**
     * Used to run parallel simulations. When parallelism is enabled in the
     * simulation settings, the simulation runs are divided between the CPU cores.
     *
     * @see com.mechalikh.pureedgesim.simulationmanager.Simulation#launchParallelSimulations()
     * @see #startSimulation()
     *
     * @param simulation    PureEdgeSim simulation object.
     * @param fromIteration The iteration/scenario from which loop will start.
     * @param step          The iteration step.
     */
    public SimulationThread(Simulation simulation, int fromIteration, int step) {
        this.simulation = simulation;
        this.fromIteration = fromIteration;
        this.step = step;
    }

    /**
     * Loops through the different scenarios, and launches the simulation manager
     * and the other modules.
     */
    public void startSimulation() {

        // The results file name prefix.
        String startTime = new SimpleDateFormat("yyyy-MM-dd_HH-mm-ss").format(new Date());

        int iteration = 1;
        int simulationId = fromIteration + 1;
        boolean isFirstIteration = true;
        SimulationManager simulationManager;
        SimLog simLog = null;

        try {
            // Repeat the operation for different numbers of devices.
            for (int it = fromIteration; it < simulation.getScenarios().size(); it += step) {

                // New SimLog for each simulation (when parallelism is enabled).
                simLog = new SimLog(startTime, isFirstIteration);

                // Clean output folder if it is the first iteration.
                if (SimulationParameters.cleanOutputFolder && isFirstIteration && fromIteration == 0) {
                    simLog.cleanOutputFolder();
                }
                isFirstIteration = false;

                // New instance of the PureEdgeSim simulation engine.
                PureEdgeSim pureEdgeSim = new PureEdgeSim();

                // Initialize the simulation manager.
                Constructor<?> simulationManagerConstructor = simulation.simulationManager.getConstructor(SimLog.class,
                        PureEdgeSim.class, int.class, int.class, Scenario.class);
                simulationManager = (SimulationManager) simulationManagerConstructor.newInstance(simLog, pureEdgeSim,
                        simulationId, iteration, simulation.getScenarios().get(it));
                simLog.initialize(simulationManager, simulation.getScenarios().get(it).getDevicesCount(),
                        simulation.getScenarios().get(it).getOrchAlgorithm(),
                        simulation.getScenarios().get(it).getOrchArchitecture());

                // Load custom classes and models.
                loadModels(simulationManager);

                // Finally, launch the simulation.
                simulationManager.startSimulation();

                // ======================
                // AI Dataset Generation
                // ======================

                if (simulationManager instanceof DefaultSimulationManager) {

                    DefaultSimulationManager aiManager =
                            (DefaultSimulationManager) simulationManager;

                    int devicesCount =
                            simulation.getScenarios().get(it).getDevicesCount();

                    int workloadIndex =
                            simulation.getScenarios().get(it).getWorkloadIndex();

                    WorkloadProfile workloadProfile =
                            getWorkloadProfile(workloadIndex);

                    String architectureName = simulation.getScenarios().get(it).getStringOrchArchitecture();

                    int repetitionIndex =
                            simulation.getScenarios().get(it).getRepetitionIndex();

                    String workloadKey = devicesCount + "_" + workloadProfile.name() + "_" + architectureName + "_" + repetitionIndex;

                    ScenarioMetrics metrics =
                            aiManager.getScenarioMetrics();

                    FeatureVector features =
                            aiManager.getFeatureVector();

                    features.setArchitecture(architectureName);

                    // Create result map for this workload
                    // Create result map for this workload
                    schedulerResults.putIfAbsent(
                            workloadKey,
                            new HashMap<>()
                    );

                    schedulerResults
                            .get(workloadKey)
                            .put(metrics.getAlgorithm(), metrics);

                    // Keep one feature vector for this workload
                    // Keep one feature vector for this workload
                    if (!workloadFeatures.containsKey(workloadKey)) {
                        workloadFeatures.put(workloadKey, features);
                    }

                    SimLog.println(
                            "AI Dataset - Collected result for " +
                                    metrics.getAlgorithm() +
                                    " (" + devicesCount + " devices)"
                    );

                    // Check whether all four schedulers have been evaluated
                    boolean allSchedulersEvaluated =
                            schedulerResults.get(workloadKey).containsKey("FCFS")
                                    && schedulerResults.get(workloadKey).containsKey("PRIORITY")
                                    && schedulerResults.get(workloadKey).containsKey("ROUND_ROBIN")
                                    && schedulerResults.get(workloadKey).containsKey("MIN_MIN");
                    // Check whether all four schedulers have been evaluated
                    if (allSchedulersEvaluated)  {

                        String bestScheduler =
                                algorithmEvaluator.evaluateBestScheduler(
                                        schedulerResults.get(workloadKey)
                                );

                        datasetGenerationManager.saveTrainingSample(
                                workloadFeatures.get(workloadKey),
                                bestScheduler
                        );

                        SimLog.println(
                                "=============================================="
                        );

                        SimLog.println(
                                "AI DATASET SAMPLE GENERATED"
                        );

                        SimLog.println(
                                "Devices       : " + devicesCount
                        );

                        SimLog.println(
                                "Schedulers    : " +
                                        schedulerResults.get(workloadKey).keySet()
                        );

                        SimLog.println(
                                "Best Scheduler: " + bestScheduler
                        );

                        SimLog.println(
                                "=============================================="
                        );
                    }
                }

                // Take a few seconds pause to display results, if parallelism is disabled.
                if (!SimulationParameters.parallelism_enabled) {
                    pause(simLog);
                }
                iteration++;
                SimLog.println("");
                SimLog.println(getClass().getSimpleName() + " - Iteration finished...");
                SimLog.println("");
                SimLog.println(
                        "######################################################################################################################################################################");

            }
            SimLog.println("%s - Simulation Finished!", this.getClass().getSimpleName());
            // Generate and save charts.
            generateCharts(simLog);

        } catch (Exception e) {
            e.printStackTrace();
            SimLog.println(
                    getClass().getSimpleName() + " - The simulation has been terminated due to an unexpected error");
            Thread.currentThread().interrupt();
        }
    }

    /**
     * A pause of a few seconds between iterations. The duration of the pause is
     * defined in the simulation parameters.
     *
     * @param simLog The simulation logger.
     */
    protected void pause(SimLog simLog) throws InterruptedException {
        // Take a few seconds pause to show the results.
        simLog.print(SimulationParameters.pauseLength + " seconds peause...");
        for (int k = 1; k <= SimulationParameters.pauseLength; k++) {
            simLog.printSameLine(".");
            Thread.sleep(1000);
        }
        SimLog.println("");
    }

    /**
     * Loads the custom models and classes that are used in the simulation, if any.
     *
     * @see #setCustomComputingNode(Class)
     * @see #setCustomEdgeOrchestrator(Class)
     * @see #setCustomEnergyModel(Class)
     * @see #setCustomMobilityModel(Class)
     * @see #setCustomNetworkModel(Class)
     * @see #setCustomTaskGenerator(Class)
     *
     * @param simulationManager the simulation manager
     */
    protected void loadModels(SimulationManager simulationManager) throws Exception {

        // Initialize the network model
        SimLog.println(this.getClass().getSimpleName() + " - Initializing the Network Module...");
        Constructor<?> networkConstructor = simulation.networkModel.getConstructor(SimulationManager.class);
        networkConstructor.newInstance(simulationManager);

        // Generate all data centers, servers, an devices
        SimLog.println(this.getClass().getSimpleName() + " - Initializing the Datacenters Manager Module...");
        new DataCentersManager(simulationManager, simulation.mobilityModel, simulation.computingNode,
                simulation.computingNodesGenerator, simulation.topologyCreator);


// Generate tasks list
        SimLog.println(
                this.getClass().getSimpleName()
                        + " - Initializing the Task Generator...");

        int devicesCount =
                simulationManager
                        .getScenario()
                        .getDevicesCount();

        int workloadIndex =
                simulationManager
                        .getScenario()
                        .getWorkloadIndex();

        WorkloadProfile workloadProfile =
                getWorkloadProfile(workloadIndex);

        int repetitionIndex =
                simulationManager
                        .getScenario()
                        .getRepetitionIndex();

        String workloadKey =
                devicesCount + "_" + workloadProfile.name() + "_" + repetitionIndex;

        WorkloadTemplate workloadTemplate =
                workloadTemplates.get(workloadKey);

        TaskGenerator tasksGenerator;

        FutureQueue<Task> taskList;

        if (workloadTemplate == null) {

            /*
             * First scheduler for this device count.
             *
             * Generate the workload normally.
             */
            Constructor<?> tasksGeneratorConstructor =
                    simulation.tasksGenerator
                            .getConstructor(SimulationManager.class);

            tasksGenerator =
                    (TaskGenerator) tasksGeneratorConstructor
                            .newInstance(simulationManager);

            if (tasksGenerator instanceof DefaultTaskGenerator) {
                ((DefaultTaskGenerator) tasksGenerator)
                        .setWorkloadProfile(workloadProfile);
            }

            taskList =
                    tasksGenerator.generate();

            /*
             * Save the generated workload template.
             */
            if (tasksGenerator instanceof DefaultTaskGenerator) {

                workloadTemplate =
                        ((DefaultTaskGenerator) tasksGenerator)
                                .getWorkloadTemplate();

                workloadTemplates.put(
                        workloadKey,
                        workloadTemplate);
            }

        } else {

            /*
             * Another scheduler is being tested with the
             * same number of devices.
             *
             * Reuse exactly the same workload template.
             */
            Constructor<?> tasksGeneratorConstructor =
                    simulation.tasksGenerator
                            .getConstructor(
                                    SimulationManager.class,
                                    WorkloadTemplate.class);

            tasksGenerator =
                    (TaskGenerator) tasksGeneratorConstructor
                            .newInstance(
                                    simulationManager,
                                    workloadTemplate);

            taskList =
                    tasksGenerator.generate();
        }

        // ==============================
        // AI Pre-Scheduling Feature Extraction
        // ==============================

        if (simulationManager instanceof DefaultSimulationManager
                && workloadTemplate != null) {

            FeatureExtractor extractor = new FeatureExtractor();

            FeatureVector features = extractor.extractFeatures(
                    workloadTemplate,
                    simulationManager
                            .getDataCentersManager()
                            .getComputingNodesGenerator()
                            .getAllNodesList()
            );

            ((DefaultSimulationManager) simulationManager)
                    .setFeatureVector(features);

            FeatureExtractorTest.printFeatureVector(features);
        }
        simulationManager.setTaskList(taskList);


        // Initialize the orchestrator
        SimLog.println(this.getClass().getSimpleName() + " - Initializing the Task Orchestrator...");
        Constructor<?> orchestratorConstructor = simulation.orchestrator.getConstructor(SimulationManager.class);
        orchestratorConstructor.newInstance(simulationManager);
        SimLog.println(this.getClass().getSimpleName() + " - All modules were successfully launched...");

    }

    /**
     * Generates graphical plots of the results at the end of the simulation (if
     * enabled).
     *
     * @param simLog the simulation logger.
     */
    protected void generateCharts(SimLog simLog) {
        if (SimulationParameters.saveCharts && !SimulationParameters.parallelism_enabled && simLog != null) {
            SimLog.println(getClass().getSimpleName() + " - Saving charts...");
            ChartsGenerator chartsGenerator = new ChartsGenerator(simLog.getFileName(".csv"));
            chartsGenerator.generate();
        }
    }

}