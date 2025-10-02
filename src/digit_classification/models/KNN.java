package digit_classification.models;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

public class KNN implements Classifier {
	
	private double[][] trainingData;
	private int[] labels;

	@Override
	public void fit(Dataset trainingSet) {
		this.trainingData = trainingSet.data;
		this.labels = trainingSet.labels;
		
	}

	@Override
	public int predictOne(double[] digitToEvaluate) {
		
		// measure distances to all items in training set
		double[] allDistances = new double[trainingData.length];
		for (int i = 0; i < trainingData.length; i++) {
			allDistances[i] = euclidianDistance(digitToEvaluate, trainingData[i]);
		}
		
		// sort results and get k smallest values
		int[] sortedLabels = sortLabelsByDistance(allDistances);
		
		// classify based on nearest neighbors labels and return the value
		return classifyByMajority(sortedLabels, 5);
	}
	
	
	private int classifyByMajority(int[] sortedLabels, int k) {
		
		int[] occurenceCount = new int[10]; // fixed size to work with 0-9 digits
		for (int i = 0; i < k; i++) {
			occurenceCount[sortedLabels[i]]++; // occurenceCount index == label
		}
		
		int bestLabel = -1;
		int bestCount = -1;
		for (int label = 0; label < occurenceCount.length; label++) {
			if (occurenceCount[label] > bestCount) {
				bestCount = occurenceCount[label];
				bestLabel = label;
			}
		}
		return bestLabel;
	}
	
	
	private int[] sortLabelsByDistance(double[] allDistances) {
		
		int[] labelsToSort = java.util.Arrays.copyOf(labels, labels.length);
		for (int i = 0; i < allDistances.length -1; i++) {
			for (int j = 0; j < allDistances.length - 1 - i; j++) {
				
				if (allDistances[j] > allDistances[j+1]) {
					double tempDistance = allDistances[j];
					allDistances[j] = allDistances[j+1];
					allDistances[j+1] = tempDistance;
					
					// adjust labelsToSort accordingly
					int tempIndex = labelsToSort[j];
					labelsToSort[j] = labelsToSort[j+1];
					labelsToSort[j+1] = tempIndex;
				}
			}
		}
		return labelsToSort;
	}

	
	private double euclidianDistance(double[] digitA, double[] digitB) {
		double sumOfSquares = 0;
		for (int i = 0; i < digitA.length; i++) {
			double dimensionDistance = digitA[i] - digitB[i];
			sumOfSquares += dimensionDistance * dimensionDistance;
		}
		return Math.sqrt(sumOfSquares);
	}
	
	
	// TODO: implement different distance measurement techniques
			
}