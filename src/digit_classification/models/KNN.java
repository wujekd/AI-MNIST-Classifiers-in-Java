package digit_classification.models;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

public class KNN implements Classifier {
	
	public enum DistanceMetric {
		EUCLIDEAN,
		MANHATTAN
	}
	
	private double[][] trainingData;
	private int[] labels;
	private final DistanceMetric distanceMetric;
	private final int kNeighbors;

	public KNN() {
		this(3, DistanceMetric.EUCLIDEAN);
	}

	public KNN(int k) {
		this(k, DistanceMetric.EUCLIDEAN);
	}

	public KNN(DistanceMetric metric) {
		this(3, metric);
	}

	public KNN(int k, DistanceMetric metric) {
		this.kNeighbors = Math.max(1, k);
		this.distanceMetric = metric;
	}

	
	// bubble sort is shit write something cooler!
	// dont sort the whole thing just store 5 neighbors - its more efficient!
	// implement max heap in order to store only k best results 
	
	
	@Override
	public void fit(Dataset trainingSet) {
		this.trainingData = trainingSet.data;
		this.labels = trainingSet.labels;
	}

	@Override
	public int[] predictAll(double[][] dataOnly) {
		long startTime = System.nanoTime();
		int[] results = new int[dataOnly.length];
		if (dataOnly.length == 0) {
			System.out.println("KNN prediction completed in 0.0 s (no samples).");
			return results;
		}
		int nextMilestone = 1;
		for (int i = 0; i < dataOnly.length; i++) {
			results[i] = predictOne(dataOnly[i]);
			int progress = (int) Math.floor(((i + 1) * 100.0) / dataOnly.length);
			if (progress >= nextMilestone) {
				System.out.println("KNN prediction progress: " + progress + "%");
				nextMilestone += 1;
			}
		}
		double durationSeconds = (System.nanoTime() - startTime) / 1_000_000_000.0;
		System.out.printf("KNN prediction completed in %.3f s.%n", durationSeconds);
		return results;
	}


	@Override
	public int predictOne(double[] digitToEvaluate) {
		
		// measure distances to all items in training set
		double[] allDistances = new double[trainingData.length];
		for (int i = 0; i < trainingData.length; i++) {
			allDistances[i] = distance(digitToEvaluate, trainingData[i]);
		}
		
		// sort results and get k smallest values
		int[] sortedLabels = sortLabelsByDistance(allDistances);
		
		// classify based on nearest neighbors labels and return the value
		return classifyByMajority(sortedLabels, kNeighbors);
	}
	
	
	private int classifyByMajority(int[] sortedLabels, int k) {
		
		int[] occurenceCount = new int[10]; // fixed size to work with 0-9 digits
		int limit = Math.min(k, sortedLabels.length);
		for (int i = 0; i < limit; i++) {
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
		
		int[] labelsToSort = new int[labels.length];
		System.arraycopy(labels, 0, labelsToSort, 0, labels.length);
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

	
	private double distance(double[] digitA, double[] digitB) {
		if (distanceMetric == DistanceMetric.MANHATTAN) {
			double sum = 0.0;
			for (int i = 0; i < digitA.length; i++) {
				sum += Math.abs(digitA[i] - digitB[i]);
			}
			return sum;
		}
		double sumOfSquares = 0;
		for (int i = 0; i < digitA.length; i++) {
			double dimensionDistance = digitA[i] - digitB[i];
			sumOfSquares += dimensionDistance * dimensionDistance;
		}
		return Math.sqrt(sumOfSquares);
	}
			
}
