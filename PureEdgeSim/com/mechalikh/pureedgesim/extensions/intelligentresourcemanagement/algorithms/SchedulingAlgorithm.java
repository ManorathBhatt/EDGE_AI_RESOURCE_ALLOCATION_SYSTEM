package com.mechalikh.pureedgesim.extensions.intelligentresourcemanagement.algorithms;

import java.util.List;

import com.mechalikh.pureedgesim.datacentersmanager.ComputingNode;
import com.mechalikh.pureedgesim.taskgenerator.Task;

public interface SchedulingAlgorithm {

    ComputingNode schedule(Task task,
                           List<ComputingNode> nodeList);

}