package digit_classification.data;

import java.util.ArrayList;
import java.util.Collections;

/*
 * Dataset manipulation helpers: merging splits, building reproducible k-fold shards,
 * and carving out tiny subsets for fast experimentation. These utilities intentionally return new
 * {@link Dataset} instances so call sites can treat them as immutable views.
 */
public final class DatasetUtils {

	private DatasetUtils() {}

	/**
	 * Concatenates two datasets into a single combined dataset.
	 */
	public static Dataset merge(Dataset firstDataset, Dataset secondDataset) {
		double[][] mergedData = new double[firstDataset.data.length + secondDataset.data.length][];
		int[] mergedLabels = new int[firstDataset.labels.length + secondDataset.labels.length];

		System.arraycopy(firstDataset.data, 0, mergedData, 0, firstDataset.data.length);
		System.arraycopy(secondDataset.data, 0, mergedData, firstDataset.data.length, secondDataset.data.length);
		System.arraycopy(firstDataset.labels, 0, mergedLabels, 0, firstDataset.labels.length);
		System.arraycopy(secondDataset.labels, 0, mergedLabels, firstDataset.labels.length, secondDataset.labels.length);

		return new Dataset(mergedData, mergedLabels);
	}

	/**
	 * Splits dataset into k shuffled folds for cross-validation.
	 */
	public static ArrayList<Dataset> kFoldSplit(Dataset dataset, int foldCount) {
		int totalSamples = dataset.data.length;
		ArrayList<Integer> shuffledIndices = new ArrayList<>(totalSamples);
		for (int sampleIndex = 0; sampleIndex < totalSamples; sampleIndex++) {
			shuffledIndices.add(sampleIndex);
		}
		Collections.shuffle(shuffledIndices);

		ArrayList<Dataset> foldSplits = new ArrayList<>();
		int samplesPerFold = (int) Math.ceil(totalSamples / (double) foldCount);
		for (int foldIndex = 0; foldIndex < foldCount; foldIndex++) {
			int foldStartIndex = foldIndex * samplesPerFold;
			int foldEndIndex = Math.min(foldStartIndex + samplesPerFold, totalSamples);
			int foldSampleCount = foldEndIndex - foldStartIndex;
			double[][] foldData = new double[foldSampleCount][dataset.data[0].length];
			int[] foldLabels = new int[foldSampleCount];
			for (int globalIndex = foldStartIndex; globalIndex < foldEndIndex; globalIndex++) {
				int originalDatasetIndex = shuffledIndices.get(globalIndex);
				foldData[globalIndex - foldStartIndex] = dataset.data[originalDatasetIndex];
				foldLabels[globalIndex - foldStartIndex] = dataset.labels[originalDatasetIndex];
			}
			foldSplits.add(new Dataset(foldData, foldLabels));
		}
		return foldSplits;
	}

	/**
	 * Returns a dataset containing only the first N samples.
	 */
	public static Dataset subset(Dataset dataset, int maxSamples) {
		if (maxSamples >= dataset.data.length) {
			return dataset;
		}
		double[][] subsetData = new double[maxSamples][dataset.data[0].length];
		int[] subsetLabels = new int[maxSamples];
		for (int sampleIndex = 0; sampleIndex < maxSamples; sampleIndex++) {
			subsetData[sampleIndex] = dataset.data[sampleIndex];
			subsetLabels[sampleIndex] = dataset.labels[sampleIndex];
		}
		return new Dataset(subsetData, subsetLabels);
	}
}
