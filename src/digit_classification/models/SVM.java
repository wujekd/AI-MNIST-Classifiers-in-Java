package digit_classification.models;

import java.util.Random;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

/**
 * Support Vector Machine classifier using the Simplified SMO algorithm
 * (see "The Simplified SMO Algorithm.pdf"). Trains ten one-vs-rest models
 * and picks the class with the largest decision value.
 */
public class SVM implements Classifier {

	private final double regularizationC;          // Soft-margin penalty factor (C in SMO).
	private final double kktTolerance;            // Allowed violation when checking KKT optimality.
	private final int maxPassesWithoutChange;     // Number of passes with zero alpha updates before stopping.
	private final int maxTrainingSamples;         // Limit on training data used per one-vs-rest model.
	private final int maxSweepsBeforeStop;        // Absolute cap on total SMO sweeps (runtime guard).
	private final KernelType kernelType;          // LINEAR vs. RBF decision.
	private final double rbfGamma;                // γ parameter for the RBF kernel.
	private final Random randomGenerator;         // Deterministic RNG for SMO heuristics/subsampling.

	private double[][] linearClassWeights;        // Learned weights for each class when using LINEAR kernel.
	private double[] linearClassBiases;           // Bias terms for linear classifiers.
	private double[][][] supportVectorsPerClass;  // Support vectors per class for kernel evaluation.
	private double[][] alphaLabelProductsPerClass;// α_i y_i coefficients for each support vector.
	private double[] kernelBiasesPerClass;        // Bias terms per class when using kernels.
	private boolean[] binaryEarlyStopFlags;       // True if a digit’s SMO run hit the sweep cap.
	private int[] binaryStopPasses;               // Pass count at which each digit stopped.
	private double[] featureMinimums;             // Per-feature minima for normalization.
	private double[] featureRanges;               // Per-feature range (max-min) for normalization.
	private int featureCount;                     // Dimensionality of the feature vectors.
	private boolean trained;                      // Indicates whether fit() has been run.

	public SVM() {
		this(2.5, 2e-4, 500, 4000, KernelType.RBF, 0.045, 42L);
	}

	public SVM(double c, double tolerance, int maxPasses, int maxTrainingSamples,
			KernelType kernelType, double gamma, long seed) {
		this.regularizationC = Math.max(0.01, c);             // keep C > 0 so SMO remains meaningful
		this.kktTolerance = Math.max(1e-5, tolerance);        // avoid zero/negative tolerance in KKT checks
		this.maxPassesWithoutChange = Math.max(1, maxPasses); // need at least one full pass
		this.maxTrainingSamples = Math.max(200, maxTrainingSamples); // ensure enough data for each one-vs-rest model
		this.maxSweepsBeforeStop = Math.max(800, maxPasses * 100);   // hard cap to prevent infinite SMO sweeps
		this.kernelType = kernelType;
		this.rbfGamma = gamma;
		this.randomGenerator = new Random(seed);
	}

	@Override
	public void fit(Dataset trainingSet) {
		if (trainingSet == null || trainingSet.data == null || trainingSet.data.length == 0) {
			throw new IllegalArgumentException("Training dataset is empty");
		}
		System.out.println("SVM training started...");
		long startTime = System.currentTimeMillis();
		this.featureCount = trainingSet.data[0].length;
		int sampleCount = Math.min(maxTrainingSamples, trainingSet.data.length);
		System.out.printf("  Using %d samples (from %d)%n", sampleCount, trainingSet.data.length);

		// Randomly sample examples to keep SMO runtime manageable on large datasets.
		int[] indices = selectRandomSubset(trainingSet.data.length, sampleCount);
		double[][] subset = new double[sampleCount][featureCount]; // Subsampled feature matrix.
		int[] labels = new int[sampleCount]; // Corresponding digit labels.
		this.featureMinimums = new double[featureCount];
		double[] featureMaximums = new double[featureCount];
		fillArray(featureMinimums, Double.POSITIVE_INFINITY);
		fillArray(featureMaximums, Double.NEGATIVE_INFINITY);

		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			// Track feature-wise min/max so we can scale each dimension individually.
			int sourceIndex = indices[sampleIndex];
			labels[sampleIndex] = trainingSet.labels[sourceIndex];
			for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
				double value = trainingSet.data[sourceIndex][featureIndex];
				subset[sampleIndex][featureIndex] = value;
				if (value < featureMinimums[featureIndex]) featureMinimums[featureIndex] = value;
				if (value > featureMaximums[featureIndex]) featureMaximums[featureIndex] = value;
			}
		}

		this.featureRanges = new double[featureCount];
		for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
			double range = featureMaximums[featureIndex] - featureMinimums[featureIndex];
			featureRanges[featureIndex] = range == 0 ? 1.0 : range;
		}

		// Convert raw vectors into normalized form before feeding Simplified SMO.
		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
				subset[sampleIndex][featureIndex] = normalize(subset[sampleIndex][featureIndex], featureIndex);
			}
		}

		this.linearClassWeights = new double[10][featureCount];
		this.linearClassBiases = new double[10];
		this.supportVectorsPerClass = new double[10][][];
		this.alphaLabelProductsPerClass = new double[10][];
		this.kernelBiasesPerClass = new double[10];
		this.binaryEarlyStopFlags = new boolean[10];
		this.binaryStopPasses = new int[10];
		int earlyStopCount = 0;
		int completedCount = 0;

		// Train a binary classifier for each digit vs. rest (one-vs-rest strategy).
		for (int digit = 0; digit < 10; digit++) {
			System.out.printf("  Training binary classifier for digit %d/10%n", digit);
			BinaryModel model = trainBinaryModel(subset, labels, digit);
			if (kernelType == KernelType.LINEAR) {
				linearClassWeights[digit] = model.weights;
				linearClassBiases[digit] = model.bias;
			} else {
				supportVectorsPerClass[digit] = model.supportVectors;
				alphaLabelProductsPerClass[digit] = model.coefficients;
				kernelBiasesPerClass[digit] = model.bias;
			}
			binaryStopPasses[digit] = model.stopPass;
			if (model.earlyStopped) {
				earlyStopCount++;
			} else {
				completedCount++;
			}
			binaryEarlyStopFlags[digit] = model.earlyStopped;
		}

		this.trained = true;
		double duration = (System.currentTimeMillis() - startTime) / 1000.0;
		System.out.printf("SVM training completed in %.2f seconds (completed=%d, early-stop=%d).%n",
				duration, completedCount, earlyStopCount);
		System.out.println("  Digit stop summary:");
		for (int digit = 0; digit < 10; digit++) {
			String status = binaryEarlyStopFlags[digit] ? "early" : "complete";
			System.out.printf("    digit %d -> %s at pass %d%n", digit, status, binaryStopPasses[digit]);
		}
	}

	@Override
	public int predictOne(double[] digitArray) {
		if (!trained) {
			throw new IllegalStateException("SVM has not been trained yet");
		}
		double[] normalizedFeatures = new double[featureCount]; // Apply same normalization used during training.
		for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
			normalizedFeatures[featureIndex] = normalize(digitArray[featureIndex], featureIndex);
		}
		int bestClass = 0;
		double bestScore = Double.NEGATIVE_INFINITY;
		// Evaluate every one-vs-rest model and take the highest decision value.
		for (int digit = 0; digit < 10; digit++) {
			double score;
			if (kernelType == KernelType.LINEAR) {
				score = dot(linearClassWeights[digit], normalizedFeatures) + linearClassBiases[digit];
			} else {
				score = evaluateKernelDecision(supportVectorsPerClass[digit], alphaLabelProductsPerClass[digit],
						kernelBiasesPerClass[digit], normalizedFeatures);
			}
			if (score > bestScore) {
				bestScore = score;
				bestClass = digit;
			}
		}
		return bestClass;
	}

	/**
	 * Trains a one-vs-rest classifier using Simplified SMO (Platt, 1998).
	 * The implementation follows the steps from "The Simplified SMO Algorithm.pdf".
	 */
	private BinaryModel trainBinaryModel(double[][] normalizedFeatures, int[] digitLabels, int positiveDigit) {
		int sampleCount = normalizedFeatures.length;
		double[] binaryLabels = new double[sampleCount];
		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			binaryLabels[sampleIndex] = digitLabels[sampleIndex] == positiveDigit ? 1.0 : -1.0;
		}

		double[] lagrangeMultipliers = new double[sampleCount];
		double bias = 0.0;
		int passesWithoutChange = 0;
		int totalPasses = 0;
		boolean terminatedEarly = false;
		int stoppingPass = 0;

		// Simplified SMO main loop: iterate until alphas converge or pass limit reached.
		while (passesWithoutChange < maxPassesWithoutChange) {
			int alphaChangesThisPass = 0;
			for (int firstIndex = 0; firstIndex < sampleCount; firstIndex++) {
				double decisionErrorFirst = decisionValue(normalizedFeatures, binaryLabels, lagrangeMultipliers, bias, firstIndex) - binaryLabels[firstIndex];

				// Check KKT conditions (see Simplified SMO step 2).
				boolean violatesLowerKKT = (binaryLabels[firstIndex] * decisionErrorFirst < -kktTolerance && lagrangeMultipliers[firstIndex] < regularizationC);
				boolean violatesUpperKKT = (binaryLabels[firstIndex] * decisionErrorFirst > kktTolerance && lagrangeMultipliers[firstIndex] > 0);
				if (!(violatesLowerKKT || violatesUpperKKT)) {
					continue;
				}

				// Select a second multiplier heuristically (Simplified SMO step 2.2).
				int secondIndex = selectSecondIndex(firstIndex, sampleCount);
				double decisionErrorSecond = decisionValue(normalizedFeatures, binaryLabels, lagrangeMultipliers, bias, secondIndex) - binaryLabels[secondIndex];

				double originalAlphaFirst = lagrangeMultipliers[firstIndex];
				double originalAlphaSecond = lagrangeMultipliers[secondIndex];

				// Compute bounds for the second alpha following Platt's SMO rules.
				double lowerBound;
				double upperBound;
				if (binaryLabels[firstIndex] == binaryLabels[secondIndex]) {
					lowerBound = Math.max(0, originalAlphaFirst + originalAlphaSecond - regularizationC);
					upperBound = Math.min(regularizationC, originalAlphaFirst + originalAlphaSecond);
				} else {
					lowerBound = Math.max(0, originalAlphaSecond - originalAlphaFirst);
					upperBound = Math.min(regularizationC, regularizationC + originalAlphaSecond - originalAlphaFirst);
				}
				if (lowerBound == upperBound) {
					continue;
				}

				double kernelFirstFirst = kernel(normalizedFeatures[firstIndex], normalizedFeatures[firstIndex]);
				double kernelSecondSecond = kernel(normalizedFeatures[secondIndex], normalizedFeatures[secondIndex]);
				double kernelFirstSecond = kernel(normalizedFeatures[firstIndex], normalizedFeatures[secondIndex]);
				double eta = 2 * kernelFirstSecond - kernelFirstFirst - kernelSecondSecond; // η from the PDF, measures second derivative.
				if (eta >= 0) {
					continue;
				}

				double updatedAlphaSecond = originalAlphaSecond - binaryLabels[secondIndex] * (decisionErrorFirst - decisionErrorSecond) / eta;
				if (updatedAlphaSecond > upperBound) updatedAlphaSecond = upperBound;
				else if (updatedAlphaSecond < lowerBound) updatedAlphaSecond = lowerBound;
				if (Math.abs(updatedAlphaSecond - originalAlphaSecond) < 1e-5) continue;

				double updatedAlphaFirst = originalAlphaFirst + binaryLabels[firstIndex] * binaryLabels[secondIndex] * (originalAlphaSecond - updatedAlphaSecond);

				lagrangeMultipliers[secondIndex] = updatedAlphaSecond;
				lagrangeMultipliers[firstIndex] = updatedAlphaFirst;

				// Update bias using the formulations from the Simplified SMO derivation (see equations for b1/b2).
				double biasCandidate1 = bias - decisionErrorFirst
						- binaryLabels[firstIndex] * (lagrangeMultipliers[firstIndex] - originalAlphaFirst) * kernelFirstFirst
						- binaryLabels[secondIndex] * (lagrangeMultipliers[secondIndex] - originalAlphaSecond) * kernelFirstSecond;
				double biasCandidate2 = bias - decisionErrorSecond
						- binaryLabels[firstIndex] * (lagrangeMultipliers[firstIndex] - originalAlphaFirst) * kernelFirstSecond
						- binaryLabels[secondIndex] * (lagrangeMultipliers[secondIndex] - originalAlphaSecond) * kernelSecondSecond;
				if (lagrangeMultipliers[firstIndex] > 0 && lagrangeMultipliers[firstIndex] < regularizationC) {
					bias = biasCandidate1;
				} else if (lagrangeMultipliers[secondIndex] > 0 && lagrangeMultipliers[secondIndex] < regularizationC) {
					bias = biasCandidate2;
				} else {
					bias = (biasCandidate1 + biasCandidate2) * 0.5;
				}

				alphaChangesThisPass++;
			}

			// If no alphas changed this sweep, increment the pass counter (Simplified SMO stopping criterion).
			passesWithoutChange = (alphaChangesThisPass == 0) ? passesWithoutChange + 1 : 0;
			totalPasses++;
			if (totalPasses % 2 == 0) {
				System.out.printf("    pass %d finished (changes=%d)%n", totalPasses, alphaChangesThisPass);
			}
			if (totalPasses >= maxSweepsBeforeStop) {
				System.out.printf("    Reached sweep cap (%d), stopping early%n", maxSweepsBeforeStop);
				terminatedEarly = true;
				stoppingPass = totalPasses;
				break;
			}
		}
		if (!terminatedEarly) {
			stoppingPass = totalPasses;
		}

		if (kernelType == KernelType.LINEAR) {
			double[] weights = new double[featureCount]; // Reconstruct primal weights: w = Σ α_i y_i x_i.
			for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
				if (lagrangeMultipliers[sampleIndex] == 0) continue;
				double coefficient = lagrangeMultipliers[sampleIndex] * binaryLabels[sampleIndex];
				for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
					weights[featureIndex] += coefficient * normalizedFeatures[sampleIndex][featureIndex];
				}
			}
			return new BinaryModel(weights, null, null, bias, terminatedEarly, stoppingPass);
		} else {
			int supportVectorCount = 0;
			for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
				if (lagrangeMultipliers[sampleIndex] > 0) supportVectorCount++;
			}
			double[][] supportVectors = new double[supportVectorCount][featureCount];
			double[] coefficients = new double[supportVectorCount]; // Store α_i y_i for kernel evaluation.
			int writeIndex = 0;
			for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
				if (lagrangeMultipliers[sampleIndex] > 0) {
					coefficients[writeIndex] = lagrangeMultipliers[sampleIndex] * binaryLabels[sampleIndex];
					supportVectors[writeIndex] = copyArray(normalizedFeatures[sampleIndex], featureCount);
					writeIndex++;
				}
			}
			return new BinaryModel(null, supportVectors, coefficients, bias, terminatedEarly, stoppingPass);
		}
	}

	private double decisionValue(double[][] trainingFeatures, double[] binaryLabels, double[] multipliers, double bias, int evaluationIndex) {
		double weightedSum = bias;
		for (int sampleIndex = 0; sampleIndex < trainingFeatures.length; sampleIndex++) {
			if (multipliers[sampleIndex] == 0) continue;
			weightedSum += multipliers[sampleIndex] * binaryLabels[sampleIndex] * kernel(trainingFeatures[sampleIndex], trainingFeatures[evaluationIndex]);
		}
		return weightedSum;
	}

	private double dot(double[] vectorA, double[] vectorB) {
		double sum = 0;
		for (int componentIndex = 0; componentIndex < vectorA.length; componentIndex++) {
			sum += vectorA[componentIndex] * vectorB[componentIndex];
		}
		return sum;
	}

	private double normalize(double value, int featureIndex) {
		// Scale to [0,1] per feature using dataset min/max, matching the preprocessing done in fit().
		return (value - featureMinimums[featureIndex]) / featureRanges[featureIndex];
	}

	private void fillArray(double[] array, double value) {
		// Lightweight alternative to Arrays.fill to avoid extra imports.
		for (int index = 0; index < array.length; index++) {
			array[index] = value;
		}
	}

	private double[] copyArray(double[] source, int length) {
		// Manual copy to avoid bringing in java.util.Arrays for a single method.
		double[] copy = new double[length];
		for (int index = 0; index < length; index++) {
			copy[index] = source[index];
		}
		return copy;
	}

	private double kernel(double[] vectorA, double[] vectorB) {
		if (kernelType == KernelType.LINEAR) {
			return dot(vectorA, vectorB);
		}
		double sum = 0;
		for (int componentIndex = 0; componentIndex < vectorA.length; componentIndex++) {
			double diff = vectorA[componentIndex] - vectorB[componentIndex];
			sum += diff * diff;
		}
		return Math.exp(-rbfGamma * sum); // Gaussian RBF kernel.
	}

	private double evaluateKernelDecision(double[][] supportVectors, double[] coefficients, double bias, double[] sample) {
		double sum = bias; // Start with bias, then add contributions from each support vector.
		if (supportVectors == null || coefficients == null) return sum;
		for (int supportIndex = 0; supportIndex < supportVectors.length; supportIndex++) {
			sum += coefficients[supportIndex] * kernel(supportVectors[supportIndex], sample);
		}
		return sum;
	}

	private int selectSecondIndex(int firstIndex, int totalSamples) {
		// Simple random heuristic from Simplified SMO: pick any other index uniformly.
		int secondIndex = randomGenerator.nextInt(totalSamples - 1);
		if (secondIndex >= firstIndex) secondIndex++;
		return secondIndex;
	}

	private int[] selectRandomSubset(int total, int sampleCount) {
		// Reservoir sampling style selection without replacement for reproducible subsampling.
		if (sampleCount >= total) {
			int[] allIndices = new int[total];
			for (int index = 0; index < total; index++) allIndices[index] = index;
			return allIndices;
		}
		int[] subset = new int[sampleCount];
		boolean[] used = new boolean[total];
		for (int subsetIndex = 0; subsetIndex < sampleCount; subsetIndex++) {
			int candidate;
			do {
				candidate = randomGenerator.nextInt(total);
			} while (used[candidate]);
			used[candidate] = true;
			subset[subsetIndex] = candidate;
		}
		return subset;
	}

	private static final class BinaryModel {
		private final double[] weights; // Only used for linear kernel.
		private final double[][] supportVectors; // Support vectors for kernel evaluation.
		private final double[] coefficients; // α_i y_i values aligned with supportVectors.
		private final double bias;
		private final boolean earlyStopped;
		private final int stopPass;

		private BinaryModel(double[] weights, double[][] supportVectors, double[] coefficients,
				double bias, boolean earlyStopped, int stopPass) {
			this.weights = weights;
			this.supportVectors = supportVectors;
			this.coefficients = coefficients;
			this.bias = bias;
			this.earlyStopped = earlyStopped;
			this.stopPass = stopPass;
		}
	}

	public enum KernelType {
		LINEAR,
		RBF
	}
}
