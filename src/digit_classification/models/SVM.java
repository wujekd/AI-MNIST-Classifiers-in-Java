package digit_classification.models;

import java.util.Random;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

/*
 *   		 ▗▄▄▖▗▖  ▗▖▗▖  ▗▖
			▐▌   ▐▌  ▐▌▐▛▚▞▜▌
	 		 ▝▀▚▖▐▌  ▐▌▐▌  ▐▌
			▗▄▄▞▘ ▝▚▞▘ ▐▌  ▐▌
			
 * Support Vector Machine classifier using a simplified SMO optimizer. Training happens per digit in
 * a one-vs-rest fashion (10 binary problems). Supports linear or RBF kernels, deterministic sample
 * subsampling, and captures telemetry (pass counts, early stop flags).
 * Prediction picks the class with the highest decision value.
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

	/**
	 * @param c soft-margin regularization parameter (higher = less tolerance for misclassification)
	 * @param tolerance KKT condition violation threshold for SMO convergence
	 * @param maxPasses maximum passes without alpha changes before stopping
	 * @param maxTrainingSamples maximum training samples to use per one-vs-rest model
	 * @param kernelType kernel function to use (LINEAR or RBF)
	 * @param gamma RBF kernel bandwidth parameter (ignored if LINEAR)
	 * @param seed random seed for reproducible subsampling
	 */
	public SVM(double c, double tolerance, int maxPasses, int maxTrainingSamples,
			KernelType kernelType, double gamma, long seed) {
		this.regularizationC = Math.max(0.01, c);
		this.kktTolerance = Math.max(1e-5, tolerance);
		this.maxPassesWithoutChange = Math.max(1, maxPasses);
		this.maxTrainingSamples = Math.max(200, maxTrainingSamples);
		this.maxSweepsBeforeStop = Math.max(800, maxPasses * 100);
		this.kernelType = kernelType;
		this.rbfGamma = gamma;
		this.randomGenerator = new Random(seed);
	}

	/**
	 * Orchestrates sampling, normalization, and training of all one-vs-rest SVM models.
	 */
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

		SubsetData subsetData = prepareNormalizedSubset(trainingSet, sampleCount);
		initializePerClassStorage();
		int completedCount = trainAllBinaryModels(subsetData.normalizedFeatures, subsetData.labels);
		int earlyStopCount = 10 - completedCount;

		this.trained = true;
		logTrainingSummary(startTime, completedCount, earlyStopCount);
	}

	/**
	 * Classifies a single feature vector by evaluating every one-vs-rest model.
	 */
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
	 * Randomly samples a subset of the dataset, captures per-feature min/max, and normalizes to [0,1].
	 */
	private SubsetData prepareNormalizedSubset(Dataset trainingSet, int sampleCount) {
		int[] sampledIndices = selectRandomSubset(trainingSet.data.length, sampleCount);
		double[][] subset = new double[sampleCount][featureCount];
		int[] labels = new int[sampleCount];

		this.featureMinimums = new double[featureCount];
		double[] featureMaximums = new double[featureCount];
		fillArray(featureMinimums, Double.POSITIVE_INFINITY);
		fillArray(featureMaximums, Double.NEGATIVE_INFINITY);

		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			int sourceIndex = sampledIndices[sampleIndex];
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

		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
				subset[sampleIndex][featureIndex] = normalize(subset[sampleIndex][featureIndex], featureIndex);
			}
		}
		return new SubsetData(subset, labels);
	}

	/**
	 * Allocates arrays that will hold per-class weights, support vectors, and bookkeeping flags.
	 */
	private void initializePerClassStorage() {
		this.linearClassWeights = new double[10][featureCount];
		this.linearClassBiases = new double[10];
		this.supportVectorsPerClass = new double[10][][];
		this.alphaLabelProductsPerClass = new double[10][];
		this.kernelBiasesPerClass = new double[10];
		this.binaryEarlyStopFlags = new boolean[10];
		this.binaryStopPasses = new int[10];
	}

	/**
	 * Runs Simplified SMO for each digit vs. rest and stores the resulting model parameters.
	 */
	private int trainAllBinaryModels(double[][] subset, int[] labels) {
		int completedCount = 0;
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
			binaryEarlyStopFlags[digit] = model.earlyStopped;
			if (!model.earlyStopped) {
				completedCount++;
			}
		}
		return completedCount;
	}

	/**
	 * Prints training duration and per-digit completion status for diagnostics.
	 */
	private void logTrainingSummary(long startTimeMillis, int completedCount, int earlyStopCount) {
		double duration = (System.currentTimeMillis() - startTimeMillis) / 1000.0;
		System.out.printf("SVM training completed in %.2f seconds (completed=%d, early-stop=%d).%n",
				duration, completedCount, earlyStopCount);
		System.out.println("  Digit stop summary:");
		for (int digit = 0; digit < 10; digit++) {
			String status = binaryEarlyStopFlags[digit] ? "early" : "complete";
			System.out.printf("    digit %d -> %s at pass %d%n", digit, status, binaryStopPasses[digit]);
		}
	}

	/**
	 * Trains a one-vs-rest classifier using Simplified SMO (Platt, 1998).
	 * Converts labels to ±1, runs SMO, then converts the multipliers into model parameters.
	 */
	private BinaryModel trainBinaryModel(double[][] normalizedFeatures, int[] digitLabels, int positiveDigit) {
		double[] binaryLabels = createBinaryLabels(digitLabels, positiveDigit);
		SmoState smoState = runSMO(normalizedFeatures, binaryLabels);
		return buildBinaryModel(normalizedFeatures, binaryLabels, smoState);
	}

	/**
	 * Converts multi-class digit labels into ±1 targets for the selected positive digit.
	 */
	private double[] createBinaryLabels(int[] digitLabels, int positiveDigit) {
		double[] binaryLabels = new double[digitLabels.length];
		for (int sampleIndex = 0; sampleIndex < digitLabels.length; sampleIndex++) {
			binaryLabels[sampleIndex] = digitLabels[sampleIndex] == positiveDigit ? 1.0 : -1.0;
		}
		return binaryLabels;
	}

	/**
	 * Executes the Simplified SMO main loop: enforces KKT conditions, updates alpha pairs,
	 * adjusts bias, and stops when convergence or the sweep cap is reached.
	 */
	private SmoState runSMO(double[][] normalizedFeatures, double[] binaryLabels) {
		int sampleCount = normalizedFeatures.length;
		double[] lagrangeMultipliers = new double[sampleCount];
		double bias = 0.0;
		int passesWithoutChange = 0;
		int totalPasses = 0;
		boolean terminatedEarly = false;
		int stoppingPass = 0;

		while (passesWithoutChange < maxPassesWithoutChange) {
			int alphaChangesThisPass = 0;
			for (int firstIndex = 0; firstIndex < sampleCount; firstIndex++) {
				double decisionErrorFirst = decisionValue(normalizedFeatures, binaryLabels, lagrangeMultipliers, bias, firstIndex) - binaryLabels[firstIndex];
				if (!violatesKktConditions(binaryLabels[firstIndex], lagrangeMultipliers[firstIndex], decisionErrorFirst)) {
					continue;
				}
				int secondIndex = selectSecondIndex(firstIndex, sampleCount);
				double decisionErrorSecond = decisionValue(normalizedFeatures, binaryLabels, lagrangeMultipliers, bias, secondIndex) - binaryLabels[secondIndex];

				AlphaUpdateResult updateResult = performAlphaUpdate(
						normalizedFeatures,
						binaryLabels,
						lagrangeMultipliers,
						firstIndex,
						secondIndex,
						decisionErrorFirst,
						decisionErrorSecond,
						bias);

				if (updateResult.updated) {
					bias = updateResult.newBias;
					alphaChangesThisPass++;
				}
			}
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
		return new SmoState(lagrangeMultipliers, bias, terminatedEarly, stoppingPass);
	}

	/**
	 * Returns true when the Karush–Kuhn–Tucker (KKT) optimality check from the SMO
	 * indicates that this sample violates the constraints and needs another update pass.
	 */
	private boolean violatesKktConditions(double label, double multiplier, double decisionError) {
		boolean violatesLowerKKT = (label * decisionError < -kktTolerance && multiplier < regularizationC);
		boolean violatesUpperKKT = (label * decisionError > kktTolerance && multiplier > 0);
		return violatesLowerKKT || violatesUpperKKT;
	}

	/**
	 * Performs the SMO alpha pair update (Simplified SMO steps 2.2–2.5) and reports whether it changed anything.
	 */
	private AlphaUpdateResult performAlphaUpdate(
			double[][] normalizedFeatures,
			double[] binaryLabels,
			double[] lagrangeMultipliers,
			int firstIndex,
			int secondIndex,
			double decisionErrorFirst,
			double decisionErrorSecond,
			double currentBias) {

		double labelFirst = binaryLabels[firstIndex];
		double labelSecond = binaryLabels[secondIndex];
		double alphaFirst = lagrangeMultipliers[firstIndex];
		double alphaSecond = lagrangeMultipliers[secondIndex];

		AlphaBounds bounds = computeAlphaBounds(labelFirst, labelSecond, alphaFirst, alphaSecond);
		if (bounds.lower == bounds.upper) {
			return AlphaUpdateResult.noChange(currentBias);
		}

		double kernelFirstFirst = kernel(normalizedFeatures[firstIndex], normalizedFeatures[firstIndex]);
		double kernelSecondSecond = kernel(normalizedFeatures[secondIndex], normalizedFeatures[secondIndex]);
		double kernelFirstSecond = kernel(normalizedFeatures[firstIndex], normalizedFeatures[secondIndex]);
		double eta = 2 * kernelFirstSecond - kernelFirstFirst - kernelSecondSecond;
		if (eta >= 0) {
			return AlphaUpdateResult.noChange(currentBias);
		}

		double updatedAlphaSecond = alphaSecond - labelSecond * (decisionErrorFirst - decisionErrorSecond) / eta;
		if (updatedAlphaSecond > bounds.upper) updatedAlphaSecond = bounds.upper;
		else if (updatedAlphaSecond < bounds.lower) updatedAlphaSecond = bounds.lower;
		if (Math.abs(updatedAlphaSecond - alphaSecond) < 1e-5) {
			return AlphaUpdateResult.noChange(currentBias);
		}

		double updatedAlphaFirst = alphaFirst + labelFirst * labelSecond * (alphaSecond - updatedAlphaSecond);
		lagrangeMultipliers[secondIndex] = updatedAlphaSecond;
		lagrangeMultipliers[firstIndex] = updatedAlphaFirst;

		double biasCandidate1 = currentBias - decisionErrorFirst
				- labelFirst * (updatedAlphaFirst - alphaFirst) * kernelFirstFirst
				- labelSecond * (updatedAlphaSecond - alphaSecond) * kernelFirstSecond;
		double biasCandidate2 = currentBias - decisionErrorSecond
				- labelFirst * (updatedAlphaFirst - alphaFirst) * kernelFirstSecond
				- labelSecond * (updatedAlphaSecond - alphaSecond) * kernelSecondSecond;
		double updatedBias;
		if (updatedAlphaFirst > 0 && updatedAlphaFirst < regularizationC) {
			updatedBias = biasCandidate1;
		} else if (updatedAlphaSecond > 0 && updatedAlphaSecond < regularizationC) {
			updatedBias = biasCandidate2;
		} else {
			updatedBias = (biasCandidate1 + biasCandidate2) * 0.5;
		}
		return AlphaUpdateResult.changed(updatedBias);
	}

	/**
	 * Computes the L/H bounds for the second alpha using Platt's rules (same-label vs. opposite-label cases).
	 */
	private AlphaBounds computeAlphaBounds(double labelFirst, double labelSecond, double alphaFirst, double alphaSecond) {
		if (labelFirst == labelSecond) {
			double lower = Math.max(0, alphaFirst + alphaSecond - regularizationC);
			double upper = Math.min(regularizationC, alphaFirst + alphaSecond);
			return new AlphaBounds(lower, upper);
		}
		double lower = Math.max(0, alphaSecond - alphaFirst);
		double upper = Math.min(regularizationC, regularizationC + alphaSecond - alphaFirst);
		return new AlphaBounds(lower, upper);
	}

	/**
	 * Builds either the linear weight vector or the support-vector representation from SMO output.
	 */
	private BinaryModel buildBinaryModel(double[][] normalizedFeatures, double[] binaryLabels, SmoState smoState) {
		double[] multipliers = smoState.lagrangeMultipliers;
		if (kernelType == KernelType.LINEAR) {
			double[] weights = new double[featureCount];
			for (int sampleIndex = 0; sampleIndex < normalizedFeatures.length; sampleIndex++) {
				if (multipliers[sampleIndex] == 0) continue;
				double coefficient = multipliers[sampleIndex] * binaryLabels[sampleIndex];
				for (int featureIndex = 0; featureIndex < featureCount; featureIndex++) {
					weights[featureIndex] += coefficient * normalizedFeatures[sampleIndex][featureIndex];
				}
			}
			return new BinaryModel(weights, null, null, smoState.bias, smoState.terminatedEarly, smoState.stoppingPass);
		}

		int supportVectorCount = 0;
		for (double multiplier : multipliers) {
			if (multiplier > 0) supportVectorCount++;
		}
		double[][] supportVectors = new double[supportVectorCount][featureCount];
		double[] coefficients = new double[supportVectorCount];
		int writeIndex = 0;
		for (int sampleIndex = 0; sampleIndex < normalizedFeatures.length; sampleIndex++) {
			if (multipliers[sampleIndex] > 0) {
				coefficients[writeIndex] = multipliers[sampleIndex] * binaryLabels[sampleIndex];
				supportVectors[writeIndex] = copyArray(normalizedFeatures[sampleIndex], featureCount);
				writeIndex++;
			}
		}
		return new BinaryModel(null, supportVectors, coefficients, smoState.bias, smoState.terminatedEarly, smoState.stoppingPass);
	}

	/**
	 * Evaluates f(x) = Σ α_i y_i K(x_i, x) + b for the sample at evaluationIndex.
	 */
	private double decisionValue(double[][] trainingFeatures, double[] binaryLabels, double[] multipliers, double bias, int evaluationIndex) {
		double weightedSum = bias;
		for (int sampleIndex = 0; sampleIndex < trainingFeatures.length; sampleIndex++) {
			if (multipliers[sampleIndex] == 0) continue;
			weightedSum += multipliers[sampleIndex] * binaryLabels[sampleIndex] * kernel(trainingFeatures[sampleIndex], trainingFeatures[evaluationIndex]);
		}
		return weightedSum;
	}

	/**
	 * Simple dot product helper to avoid extra dependencies.
	 */
	private double dot(double[] vectorA, double[] vectorB) {
		double sum = 0;
		for (int componentIndex = 0; componentIndex < vectorA.length; componentIndex++) {
			sum += vectorA[componentIndex] * vectorB[componentIndex];
		}
		return sum;
	}

	/**
	 * Scales a single feature dimension into [0,1] using previously tracked min/max.
	 */
	private double normalize(double value, int featureIndex) {
		// Scale to [0,1] per feature using dataset min/max, matching the preprocessing done in fit().
		return (value - featureMinimums[featureIndex]) / featureRanges[featureIndex];
	}

	/**
	 * Lightweight replacement for Arrays.fill (keeps imports minimal).
	 */
	private void fillArray(double[] array, double value) {
		// Lightweight alternative to Arrays.fill to avoid extra imports.
		for (int index = 0; index < array.length; index++) {
			array[index] = value;
		}
	}

	/**
	 * Manual array copy to avoid pulling in java.util.Arrays for one method.
	 */
	private double[] copyArray(double[] source, int length) {
		// Manual copy to avoid bringing in java.util.Arrays for a single method.
		double[] copy = new double[length];
		for (int index = 0; index < length; index++) {
			copy[index] = source[index];
		}
		return copy;
	}

	/**
	 * Computes either the linear or RBF kernel between two feature vectors.
	 */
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

	/**
	 * Evaluates the kernel decision function using stored support vectors and α_i y_i coefficients.
	 */
	private double evaluateKernelDecision(double[][] supportVectors, double[] coefficients, double bias, double[] sample) {
		double sum = bias; // Start with bias, then add contributions from each support vector.
		if (supportVectors == null || coefficients == null) return sum;
		for (int supportIndex = 0; supportIndex < supportVectors.length; supportIndex++) {
			sum += coefficients[supportIndex] * kernel(supportVectors[supportIndex], sample);
		}
		return sum;
	}

	/**
	 * Simplified SMO heuristic for picking a distinct second alpha index (uniform random).
	 */
	private int selectSecondIndex(int firstIndex, int totalSamples) {
		// Simple random heuristic from Simplified SMO: pick any other index uniformly.
		int secondIndex = randomGenerator.nextInt(totalSamples - 1);
		if (secondIndex >= firstIndex) secondIndex++;
		return secondIndex;
	}

	/**
	 * Samples without replacement to keep SMO training manageable on large datasets.
	 */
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

	/**
	 * Holds the parameters of a trained binary classifier (either linear weights or support vectors).
	 */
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

	/**
	 * Container for the SMO loop output.
	 */
	private static final class SmoState {
		private final double[] lagrangeMultipliers;
		private final double bias;
		private final boolean terminatedEarly;
		private final int stoppingPass;

		private SmoState(double[] lagrangeMultipliers, double bias, boolean terminatedEarly, int stoppingPass) {
			this.lagrangeMultipliers = lagrangeMultipliers;
			this.bias = bias;
			this.terminatedEarly = terminatedEarly;
			this.stoppingPass = stoppingPass;
		}
	}

	/**
	 * Stores the computed lower/upper bounds for the second alpha in SMO.
	 */
	private static final class AlphaBounds {
		private final double lower;
		private final double upper;

		private AlphaBounds(double lower, double upper) {
			this.lower = lower;
			this.upper = upper;
		}
	}

	/**
	 * Indicates whether an alpha pair changed and carries the updated bias value.
	 */
	private static final class AlphaUpdateResult {
		private final boolean updated;
		private final double newBias;

		private AlphaUpdateResult(boolean updated, double newBias) {
			this.updated = updated;
			this.newBias = newBias;
		}

		private static AlphaUpdateResult noChange(double bias) {
			return new AlphaUpdateResult(false, bias);
		}

		private static AlphaUpdateResult changed(double bias) {
			return new AlphaUpdateResult(true, bias);
		}
	}

	/**
	 * Data transfer object for normalized features and labels.
	 */
	private static final class SubsetData {
		private final double[][] normalizedFeatures;
		private final int[] labels;

		private SubsetData(double[][] normalizedFeatures, int[] labels) {
			this.normalizedFeatures = normalizedFeatures;
			this.labels = labels;
		}
	}

	public enum KernelType {
		LINEAR,
		RBF
	}
}
