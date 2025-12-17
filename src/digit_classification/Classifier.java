package digit_classification;

import digit_classification.data.Dataset;

/*
 * Core classifier contract shared by every MNIST model implementation in this workspace.
 */
public interface Classifier {
	void fit(Dataset trainingSet);
	int predictOne(double[] digitArray);
	default int[] predictAll(double[][] dataOnly) {
		int[] predictions = new int[dataOnly.length];
		for (int sampleIndex = 0; sampleIndex < dataOnly.length; sampleIndex++) {
			predictions[sampleIndex] = predictOne(dataOnly[sampleIndex]);
		}
		return predictions;
	}
}
