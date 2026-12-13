package com.mechalikh.pureedgesim.ai;

import java.util.List;

import com.mechalikh.pureedgesim.simulationmanager.SimLog;
import com.mechalikh.pureedgesim.simulationmanager.SimulationManager;
import com.mechalikh.pureedgesim.taskgenerator.Task;

public class SimulationMetricsCollector {

    public ScenarioMetrics collect(SimulationManager simulationManager) {

        SimLog simLog = simulationManager.getSimulationLogger();
        List<Task> finishedTasks = simulationManager.getFinishedTaskList();

        double successRate = calculateSuccessRate(simLog);
        double averageDelay = calculateAverageDelay(finishedTasks);

        // We'll implement these in the next step
        double makespan = calculateMakespan(finishedTasks);
        double energyConsumption = simLog.getTotalEnergyConsumption();

        return new ScenarioMetrics(
                "",
                makespan,
                averageDelay,
                energyConsumption,
                successRate
        );
    }

    private double calculateSuccessRate(SimLog simLog) {

        if (simLog.getTasksSent() == 0)
            return 0;

        return ((double)(simLog.getTasksSent() - simLog.getTasksFailed())
                / simLog.getTasksSent()) * 100.0;
    }

    private double calculateAverageDelay(List<Task> finishedTasks) {

        if (finishedTasks.isEmpty())
            return 0;

        double totalDelay = 0;

        for (Task task : finishedTasks) {
            totalDelay += task.getTotalDelay();
        }

        return totalDelay / finishedTasks.size();
    }

    private double calculateMakespan(List<Task> finishedTasks) {

        double makespan = 0.0;

        for (Task task : finishedTasks) {
            makespan = Math.max(makespan, task.getExecutionFinishTime());
        }

        return makespan;
    }
}