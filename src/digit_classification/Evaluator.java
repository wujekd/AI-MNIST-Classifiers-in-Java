package digit_classification;
import java.util.ArrayList;

import digit_classification.data.Dataset;
import digit_classification.data.DatasetUtils;
import digit_classification.experiments.ExperimentLogger;
import digit_classification.experiments.ModelFactory;
import digit_classification.experiments.ParameterSet;

public final class Evaluator {
	
	// A stateless utility which provides a consistent protocol for evaluating Classifiers (models), hopefully
	public static double accuracyTest(Classifier classifier, Dataset trainingDataset, Dataset testDataset, long[] durationNanosHolder) {
		long start = System.nanoTime();
		classifier.fit(trainingDataset);
		int[] results = classifier.predictAll(testDataset.data);
		int correctResults = 0;
		for (int i = 0; i < results.length; i++) {
			if (results[i] == testDataset.labels[i]) correctResults++;
		}
		double accuracy = correctResults / (double) results.length;
		if (durationNanosHolder != null && durationNanosHolder.length > 0) {
			durationNanosHolder[0] = System.nanoTime() - start;
		}
		return accuracy;
	}

	public static void runSweep(
			Dataset dataset,
			int folds,
			String modelName,
			ModelFactory factory,
			ArrayList<ParameterSet> paramGrid,
			String logFile) {

		ArrayList<Dataset> splits = DatasetUtils.kFoldSplit(dataset, folds);
		for (ParameterSet params : paramGrid) {
			double cumulative = 0.0;
			double cumulativeTime = 0.0;
			for (int fold = 0; fold < folds; fold++) {
				Dataset train = mergeAllExcept(splits, fold);
				Dataset test = splits.get(fold);
				Classifier model = factory.create(params);
				long[] durationHolder = new long[1];
				double accuracy = accuracyTest(model, train, test, durationHolder);
				double seconds = durationHolder[0] / 1_000_000_000.0;
				cumulative += accuracy;
				cumulativeTime += seconds;
				String foldLabel = String.format("%d/%d", fold + 1, folds);
				ExperimentLogger.logConsole(modelName, params, foldLabel, accuracy, seconds);
				ExperimentLogger.logCsv(logFile, modelName, params, foldLabel, accuracy, seconds);
			}
			double average = cumulative / folds;
			double avgTime = cumulativeTime / folds;
			ExperimentLogger.logConsole(modelName, params, "Average", average, avgTime);
			ExperimentLogger.logCsv(logFile, modelName, params, "Average", average, avgTime);
		}
	}

	private static Dataset mergeAllExcept(ArrayList<Dataset> splits, int excludedIndex) {
		ArrayList<double[]> mergedData = new ArrayList<>();
		ArrayList<Integer> mergedLabels = new ArrayList<>();
		for (int i = 0; i < splits.size(); i++) {
			if (i == excludedIndex) continue;
			Dataset split = splits.get(i);
			for (double[] data : split.data) mergedData.add(data);
			for (int label : split.labels) mergedLabels.add(label);
		}
		double[][] data = mergedData.toArray(new double[0][]);
		int[] labels = mergedLabels.stream().mapToInt(Integer::intValue).toArray();
		return new Dataset(data, labels);
	}
}
