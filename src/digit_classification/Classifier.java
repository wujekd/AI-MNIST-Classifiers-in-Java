package digit_classification;

import digit_classification.data.Dataset;

public interface Classifier {
	
	// train / load data
	void fit(Dataset trainingSet);
	
	// evaluate a single digit
	int predictOne(double[] digitArray);
	
	// evaluate a Dataset
	default int[] predictAll(double[][] dataOnly) {
		int[] results = new int[dataOnly.length];
		for (int i = 0; i < dataOnly.length; i ++) {
			results[i] = predictOne(dataOnly[i]);
		}
		return results;
	}
}
