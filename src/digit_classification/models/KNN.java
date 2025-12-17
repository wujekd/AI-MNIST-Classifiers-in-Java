package digit_classification.models;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

/*
 *			▗▖ ▗▖▗▖  ▗▖▗▖  ▗▖
 *			▐▌▗▞▘▐▛▚▖▐▌▐▛▚▖▐▌
 *			▐▛▚▖ ▐▌ ▝▜▌▐▌ ▝▜▌
 *			▐▌ ▐▌▐▌  ▐▌▐▌  ▐▌
 *
 *	Simple and effective! Classifies based on dominating class among k closest datapoints.
 *	Calculated the distance with Euclidean distance (beats Manhattan).
 *
 */
public class KNN implements Classifier {

	private static final int DEFAULT_NEIGHBOR_COUNT = 3;
	private static final int MINIMUM_NEIGHBOR_COUNT = 1;
	private static final double NANOSECONDS_PER_SECOND = 1_000_000_000.0;
	private static final int ONE_HUNDRED_PERCENT = 100;
	private static final int PROGRESS_PERCENT_INCREMENT = 1; // For progress logging
	private static final int DIGIT_LABEL_COUNT = 10;
	private static final double ZERO_DURATION_SECONDS = 0.0;
	
	public enum DistanceMetric {
		EUCLIDEAN,
		MANHATTAN
	}
	
	// Training set references and configuration chosen by the caller.
	private double[][] trainingData;
	private int[] labels;
	private final DistanceMetric distanceMetric;
	private final int kNeighbors;

	public KNN() {
		this(DEFAULT_NEIGHBOR_COUNT, DistanceMetric.EUCLIDEAN);
	}

	/**
	 * @param k number of nearest neighbors to consider for voting
	 */
	public KNN(int k) {
		this(k, DistanceMetric.EUCLIDEAN);
	}

	/**
	 * @param metric distance metric to use (EUCLIDEAN or MANHATTAN)
	 */
	public KNN(DistanceMetric metric) {
		this(DEFAULT_NEIGHBOR_COUNT, metric);
	}

	/**
	 * @param k number of nearest neighbors to consider for voting
	 * @param metric distance metric to use (EUCLIDEAN or MANHATTAN)
	 */
	public KNN(int k, DistanceMetric metric) {
		this.kNeighbors = Math.max(MINIMUM_NEIGHBOR_COUNT, k);
		this.distanceMetric = metric;
	}

	
	@Override
	public void fit(Dataset trainingSet) {
		// Persist the dataset so prediction can compute distances against every stored exemplar.
		this.trainingData = trainingSet.data;
		this.labels = trainingSet.labels;
	}

	/**
	 * Predicts labels for an arbitrary batch while reporting coarse progress updates.
	 */
	@Override
	public int[] predictAll(double[][] dataOnly) {
		long startTime = System.nanoTime();
		int[] results = new int[dataOnly.length];
		if (dataOnly.length == 0) {
			System.out.println("KNN prediction completed in " + ZERO_DURATION_SECONDS + " s (no samples).");
			return results;
		}
		// Emit coarse-grained progress events every percent so long-running sweeps show liveness.
		int nextMilestonePercent = PROGRESS_PERCENT_INCREMENT;
		for (int sampleIndex = 0; sampleIndex < dataOnly.length; sampleIndex++) {
			results[sampleIndex] = predictOne(dataOnly[sampleIndex]);
			int progressPercent = (int) Math.floor(((sampleIndex + 1) * (double) ONE_HUNDRED_PERCENT) / dataOnly.length);
			if (progressPercent >= nextMilestonePercent) {
				System.out.println("KNN prediction progress: " + progressPercent + "%");
				nextMilestonePercent += PROGRESS_PERCENT_INCREMENT;
			}
		}
		double durationSeconds = (System.nanoTime() - startTime) / NANOSECONDS_PER_SECOND;
		System.out.printf("KNN prediction completed in %.3f s.%n", durationSeconds);
		return results;
	}

	/**
	 * Classifies a single sample by scanning the stored training set and selecting the nearest
	 * neighbors on the fly.
	 */
	@Override
	public int predictOne(double[] digitToEvaluate) {
		if (trainingData == null || trainingData.length == 0) {
			throw new IllegalStateException("KNN model must be fitted before prediction.");
		}
		
		int neighborCount = Math.min(kNeighbors, trainingData.length);
		// Maintain a partial heap of the k best neighbors seen so far.
		double[] bestDistances = new double[neighborCount];
		int[] bestLabels = new int[neighborCount];
		int filledNeighborCount = 0;
		int worstIndex = -1;
		double worstDistance = Double.NEGATIVE_INFINITY;
		
		// Sweep through every stored exemplar and maintain the active set of best matches.
		for (int trainingSampleIndex = 0; trainingSampleIndex < trainingData.length; trainingSampleIndex++) {
			double currentDistance = distance(digitToEvaluate, trainingData[trainingSampleIndex]);
			if (filledNeighborCount < neighborCount) {
				bestDistances[filledNeighborCount] = currentDistance;
				bestLabels[filledNeighborCount] = labels[trainingSampleIndex];
				if (currentDistance > worstDistance) {
					worstDistance = currentDistance;
					worstIndex = filledNeighborCount;
				}
				filledNeighborCount++;
			} else if (currentDistance < worstDistance) {
				bestDistances[worstIndex] = currentDistance;
				bestLabels[worstIndex] = labels[trainingSampleIndex];
				// Recompute which slot now represents the "worst" retained neighbor.
				worstIndex = 0;
				worstDistance = bestDistances[0];
				for (int neighborIndex = 1; neighborIndex < neighborCount; neighborIndex++) {
					if (bestDistances[neighborIndex] > worstDistance) {
						worstDistance = bestDistances[neighborIndex];
						worstIndex = neighborIndex;
					}
				}
			}
		}
		
		return classifyByMajority(bestLabels, filledNeighborCount);
	}
	
	
	/**
	 * Converts the retained neighbor labels into a single prediction via majority voting.
	 */
	private int classifyByMajority(int[] neighborLabels, int count) {
		
		// Tally votes across the fixed [0-9] label space for MNIST.
		int[] occurenceCount = new int[DIGIT_LABEL_COUNT];
		for (int neighborIndex = 0; neighborIndex < count; neighborIndex++) {
			occurenceCount[neighborLabels[neighborIndex]]++;
		}
		
		int bestLabel = -1;
		int bestCount = -1;
		for (int labelIndex = 0; labelIndex < occurenceCount.length; labelIndex++) {
			if (occurenceCount[labelIndex] > bestCount) {
				bestCount = occurenceCount[labelIndex];
				bestLabel = labelIndex;
			}
		}
		return bestLabel;
	}
	
	
	/**
	 * Computes a distance between two feature vectors using the configured metric.
	 */
	private double distance(double[] digitA, double[] digitB) {
		// Distance metric is pluggable so sweeps can explore L1 vs. L2 neighborhoods.
		if (distanceMetric == DistanceMetric.MANHATTAN) {
			double sum = 0.0;
			for (int dimensionIndex = 0; dimensionIndex < digitA.length; dimensionIndex++) {
				sum += Math.abs(digitA[dimensionIndex] - digitB[dimensionIndex]);
			}
			return sum;
		}
		double sumOfSquares = 0;
		for (int dimensionIndex = 0; dimensionIndex < digitA.length; dimensionIndex++) {
			double dimensionDistance = digitA[dimensionIndex] - digitB[dimensionIndex];
			sumOfSquares += dimensionDistance * dimensionDistance;
		}
		return Math.sqrt(sumOfSquares);
	}
			
}
