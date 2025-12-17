package digit_classification;

import java.util.ArrayList;

import digit_classification.data.Dataset;
import digit_classification.data.DatasetUtils;
import digit_classification.experiments.ExperimentLogger;
import digit_classification.experiments.ModelFactory;
import digit_classification.experiments.ParameterSet;

/* Evaluator Class
 *
 * Centralized evaluation utilities. Provides a consistent measurement contract for all
 * {@link Classifier} implementations.
 */
public final class Evaluator {
	
	/**
	 * Trains the classifier and computes accuracy on the test set, optionally recording duration.
	 */
	public static double accuracyTest(Classifier classifier, Dataset trainingDataset, Dataset testDataset, long[] durationNanosHolder) {
		long startTimeNanos = System.nanoTime();
		classifier.fit(trainingDataset);
		int[] predictions = classifier.predictAll(testDataset.data);
		int correctPredictionCount = 0;
		for (int sampleIndex = 0; sampleIndex < predictions.length; sampleIndex++) {
			if (predictions[sampleIndex] == testDataset.labels[sampleIndex]) {
				correctPredictionCount++;
			}
		}
		double accuracy = correctPredictionCount / (double) predictions.length;
		if (durationNanosHolder != null && durationNanosHolder.length > 0) {
			durationNanosHolder[0] = System.nanoTime() - startTimeNanos;
		}
		return accuracy;
	}

	/**
	 * Generic k-fold harness shared by every model sweep. Accepts a merged dataset, splits it into
	 * {@code folds} partitions, and for each parameter set trains on k-1 folds while holding the remaining
	 * one out for validation. Timing/accuracy telemetry is logged via {@link ExperimentLogger}.
	 */
	public static void runSweep(
			Dataset dataset,
			int foldCount,
			String modelName,
			ModelFactory factory,
			ArrayList<ParameterSet> parameterGrid,
			String logFile) {

		ArrayList<Dataset> foldSplits = DatasetUtils.kFoldSplit(dataset, foldCount);
		for (ParameterSet parameterSet : parameterGrid) {
			double cumulativeAccuracy = 0.0;
			double cumulativeTimeSeconds = 0.0;
			for (int foldIndex = 0; foldIndex < foldCount; foldIndex++) {
				Dataset trainingData = mergeAllExcept(foldSplits, foldIndex);
				Dataset testData = foldSplits.get(foldIndex);
				Classifier model = factory.create(parameterSet);
				long[] durationNanosHolder = new long[1];
				double accuracy = accuracyTest(model, trainingData, testData, durationNanosHolder);
				double durationSeconds = durationNanosHolder[0] / 1_000_000_000.0;
				cumulativeAccuracy += accuracy;
				cumulativeTimeSeconds += durationSeconds;
				String foldLabel = String.format("%d/%d", foldIndex + 1, foldCount);
				ExperimentLogger.logConsole(modelName, parameterSet, foldLabel, accuracy, durationSeconds);
				ExperimentLogger.logCsv(logFile, modelName, parameterSet, foldLabel, accuracy, durationSeconds);
			}
			double averageAccuracy = cumulativeAccuracy / foldCount;
			double averageTimeSeconds = cumulativeTimeSeconds / foldCount;
			ExperimentLogger.logConsole(modelName, parameterSet, "Average", averageAccuracy, averageTimeSeconds);
			ExperimentLogger.logCsv(logFile, modelName, parameterSet, "Average", averageAccuracy, averageTimeSeconds);
		}
	}

	/**
	 * Runs a 2-fold evaluation using the original dataset boundary (dataset1 vs dataset2).
	 */
	/**
	 *  Original Split Test no preprocessor entry point
	 */
	public static void runOriginalSplitTwoFold(
			Dataset firstSplit,
			Dataset secondSplit,
			String modelName,
			ModelFactory factory,
			ArrayList<ParameterSet> parameterGrid,
			String logFile) {
		runOriginalSplitTwoFold(firstSplit, secondSplit, modelName, factory, parameterGrid, logFile, null);
	}

	/**
	 * Extended overload that accepts an {@link OriginalSplitPreprocessor}.
	 * This allows processing like Principal Component Analysis or Sliding Window
	 */
	public static void runOriginalSplitTwoFold(
			Dataset firstSplit,
			Dataset secondSplit,
			String modelName,
			ModelFactory factory,
			ArrayList<ParameterSet> parameterGrid,
			String logFile,
			OriginalSplitPreprocessor preprocessor) {

		if (firstSplit == null || secondSplit == null) {
			throw new IllegalArgumentException("Both dataset splits must be provided.");
		}

		for (ParameterSet parameterSet : parameterGrid) {
			double cumulativeAccuracy = 0.0;
			double cumulativeTimeSeconds = 0.0;

			Dataset[] trainingSplits = new Dataset[] { firstSplit, secondSplit };
			Dataset[] testingSplits = new Dataset[] { secondSplit, firstSplit };

			for (int foldIndex = 0; foldIndex < 2; foldIndex++) {
				Dataset trainingData = trainingSplits[foldIndex];
				Dataset testData = testingSplits[foldIndex];
				DatasetPair preprocessedPair;
				if (preprocessor != null) {
					preprocessedPair = preprocessor.prepare(trainingData, testData, parameterSet);
				} else {
					preprocessedPair = new DatasetPair(trainingData, testData);
				}
				Classifier model = factory.create(parameterSet);
				long[] durationNanosHolder = new long[1];
				double accuracy = accuracyTest(model, preprocessedPair.train, preprocessedPair.test, durationNanosHolder);
				double durationSeconds = durationNanosHolder[0] / 1_000_000_000.0;
				cumulativeAccuracy += accuracy;
				cumulativeTimeSeconds += durationSeconds;
				String foldLabel = String.format("%d/2", foldIndex + 1);
				ExperimentLogger.logConsole(modelName, parameterSet, foldLabel, accuracy, durationSeconds);
				ExperimentLogger.logCsv(logFile, modelName, parameterSet, foldLabel, accuracy, durationSeconds);
			}
			double averageAccuracy = cumulativeAccuracy / 2.0;
			double averageTimeSeconds = cumulativeTimeSeconds / 2.0;
			ExperimentLogger.logConsole(modelName, parameterSet, "Average", averageAccuracy, averageTimeSeconds);
			ExperimentLogger.logCsv(logFile, modelName, parameterSet, "Average", averageAccuracy, averageTimeSeconds);
		}
	}

	/**
	 * Optional callback used by {@link #runOriginalSplitTwoFold} to transform the train/test folds
	 * before fitting. Lets callers insert PCA, augmentation, etc., without re-implementing fold logic.
	 */
	public interface OriginalSplitPreprocessor {
		DatasetPair prepare(Dataset trainingData, Dataset testData, ParameterSet parameterSet);
	}

	public static final class DatasetPair {
		public final Dataset train;
		public final Dataset test;

		public DatasetPair(Dataset trainingDataset, Dataset testDataset) {
			this.train = trainingDataset;
			this.test = testDataset;
		}
	}

	/**
	 * Merges all folds except the one at excludedFoldIndex to form a training set.
	 */
	private static Dataset mergeAllExcept(ArrayList<Dataset> foldSplits, int excludedFoldIndex) {
		ArrayList<double[]> mergedFeatureRows = new ArrayList<>();
		ArrayList<Integer> mergedLabelValues = new ArrayList<>();
		for (int foldIndex = 0; foldIndex < foldSplits.size(); foldIndex++) {
			if (foldIndex == excludedFoldIndex) {
				continue;
			}
			Dataset currentFold = foldSplits.get(foldIndex);
			for (double[] featureRow : currentFold.data) {
				mergedFeatureRows.add(featureRow);
			}
			for (int labelValue : currentFold.labels) {
				mergedLabelValues.add(labelValue);
			}
		}
		double[][] combinedFeatures = mergedFeatureRows.toArray(new double[0][]);
		int[] combinedLabels = mergedLabelValues.stream().mapToInt(Integer::intValue).toArray();
		return new Dataset(combinedFeatures, combinedLabels);
	}
}
