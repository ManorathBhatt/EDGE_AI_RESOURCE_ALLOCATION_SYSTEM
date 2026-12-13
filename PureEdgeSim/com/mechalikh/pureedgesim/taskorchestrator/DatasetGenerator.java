package com.mechalikh.pureedgesim.taskorchestrator;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.List;
import java.util.Map;

import com.mechalikh.pureedgesim.datacentersmanager.ComputingNode;
import com.mechalikh.pureedgesim.taskgenerator.Task;

public class DatasetGenerator {

    private PrintWriter writer;

    public DatasetGenerator() {

        try {

            File folder = new File("ai_dataset");

            if (!folder.exists()) {
                folder.mkdirs();
            }

            File file = new File(folder, "dataset.csv");

            boolean newFile = !file.exists();

            writer = new PrintWriter(new FileWriter(file, true));

            if (newFile) {

                writer.println(
                        "TaskLength,"
                                + "Queue1,Queue2,Queue3,Queue4,Queue5,"
                                + "MIPS1,MIPS2,MIPS3,MIPS4,MIPS5,"
                                + "BestNode");

                writer.flush();
            }

        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    public void saveTask(Task task,
                         List<ComputingNode> nodeList,
                         Map<Integer, Integer> historyMap,
                         ComputingNode bestNode) {

        StringBuilder row = new StringBuilder();

        // Task Length
        row.append(task.getLength());

        // Queue length of each Edge Datacenter
        for (ComputingNode node : nodeList) {
            row.append(",");

            int queue = historyMap.getOrDefault(node.getId(), 0);
            row.append(queue);
        }

        // MIPS of each Edge Datacenter
        for (ComputingNode node : nodeList) {
            row.append(",");
            row.append(node.getTotalMipsCapacity());
        }

        // Selected Node
        row.append(",");
        row.append(bestNode.getId());

        writer.println(row.toString());
        writer.flush();
    }

    public void close() {
        writer.close();
    }
}