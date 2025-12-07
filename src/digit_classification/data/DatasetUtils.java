package digit_classification.data;

import java.util.ArrayList;
import java.util.Collections;

public final class DatasetUtils {

	private DatasetUtils() {}

	public static Dataset merge(Dataset a, Dataset b) {
		double[][] mergedData = new double[a.data.length + b.data.length][];
		int[] mergedLabels = new int[a.labels.length + b.labels.length];

		System.arraycopy(a.data, 0, mergedData, 0, a.data.length);
		System.arraycopy(b.data, 0, mergedData, a.data.length, b.data.length);
		System.arraycopy(a.labels, 0, mergedLabels, 0, a.labels.length);
		System.arraycopy(b.labels, 0, mergedLabels, a.labels.length, b.labels.length);

		return new Dataset(mergedData, mergedLabels);
	}

	public static ArrayList<Dataset> kFoldSplit(Dataset dataset, int folds) {
		int total = dataset.data.length;
		ArrayList<Integer> indices = new ArrayList<>(total);
		for (int i = 0; i < total; i++) {
			indices.add(i);
		}
		Collections.shuffle(indices);

		ArrayList<Dataset> splits = new ArrayList<>();
		int foldSize = (int) Math.ceil(total / (double) folds);
		for (int fold = 0; fold < folds; fold++) {
			int start = fold * foldSize;
			int end = Math.min(start + foldSize, total);
			int size = end - start;
			double[][] foldData = new double[size][dataset.data[0].length];
			int[] foldLabels = new int[size];
			for (int i = start; i < end; i++) {
				int sourceIndex = indices.get(i);
				foldData[i - start] = dataset.data[sourceIndex];
				foldLabels[i - start] = dataset.labels[sourceIndex];
			}
			splits.add(new Dataset(foldData, foldLabels));
		}
		return splits;
	}

	public static Dataset subset(Dataset dataset, int maxSamples) {
		if (maxSamples >= dataset.data.length) {
			return dataset;
		}
		double[][] data = new double[maxSamples][dataset.data[0].length];
		int[] labels = new int[maxSamples];
		for (int i = 0; i < maxSamples; i++) {
			data[i] = dataset.data[i];
			labels[i] = dataset.labels[i];
		}
		return new Dataset(data, labels);
	}
}
