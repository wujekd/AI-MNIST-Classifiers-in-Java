package digit_classification;
import digit_classification.data.Dataset;

public final class Evaluator {
	
	// A stateless utility which provides a consistent protocol for evaluating Classifiers (models), hopefully
	public static double accuracyTest(Classifier classifier, Dataset trainingDataset, Dataset testDataset) {
		classifier.fit(trainingDataset);
		int[] results = classifier.predictAll(testDataset.data);
		int correctResults = 0;
		for (int i = 0; i < results.length; i++) {
			if (results[i] == testDataset.labels[i]) correctResults++;
		}
		return correctResults / (double) results.length;
	}
}