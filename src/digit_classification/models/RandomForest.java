package digit_classification.models;

import java.util.ArrayList;
import java.util.Random;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

/**
 * Random Forest tailored for the flattened 8x8 MNIST digits. Each tree trains on a bootstrapped
 * sample with a random feature subset per split, then votes via majority for the final class. This
 * provides a non-neural baseline that still captures non-linear decision boundaries while keeping
 * the implementation compact enough to live entirely in-source for the project.
 */

public class RandomForest implements Classifier {

	// Hyperparameters
	private final int numTrees;             // Number of trees in the ensemble
	private final int maxDepth;             // Maximum depth each tree can grow
	private final int minSamplesSplit;      // Minimum samples required to split a node
	private final double featureSampleRatio;// Fraction of features considered per split
	private final Random random;            // RNG for bootstrapping and feature sampling

	// Trained state
	private ArrayList<DecisionTree> trees;  // Collection of trained decision trees
	private int numClasses = 10;            // Number of output classes (defaults to digits 0-9)

	public RandomForest() {
		this(25, 12, 5, 0.3, System.currentTimeMillis());
	}

	/**
	 * @param numTrees number of decision trees in the ensemble
	 * @param maxDepth maximum depth each tree can grow
	 * @param minSamplesSplit minimum samples required to split a node
	 * @param featureSampleRatio fraction of features considered at each split (0.0 to 1.0)
	 */
	public RandomForest(int numTrees, int maxDepth, int minSamplesSplit, double featureSampleRatio) {
		this(numTrees, maxDepth, minSamplesSplit, featureSampleRatio, System.currentTimeMillis());
	}
	
	/**
	 * @param numTrees number of decision trees in the ensemble
	 * @param maxDepth maximum depth each tree can grow
	 * @param minSamplesSplit minimum samples required to split a node
	 * @param featureSampleRatio fraction of features considered at each split (0.0 to 1.0)
	 * @param seed random seed for reproducible bootstrapping and feature sampling
	 */
	public RandomForest(int numTrees, int maxDepth, int minSamplesSplit, double featureSampleRatio, long seed) {
		this.numTrees = Math.max(1, numTrees);
		this.maxDepth = Math.max(1, maxDepth);
		this.minSamplesSplit = Math.max(2, minSamplesSplit);
		this.featureSampleRatio = Math.min(1.0, Math.max(0.05, featureSampleRatio));
		this.random = new Random(seed);
	}

	/**
	 * Trains the forest by building each tree on a bootstrapped sample of the training data.
	 */
	@Override
	public void fit(Dataset trainingSet) {
		double[][] data = trainingSet.data;
		int[] labels = trainingSet.labels;
		if (data == null || data.length == 0) {
			throw new IllegalArgumentException("Training data is empty");
		}
		int featureCount = data[0].length;
		int maxLabel = 0;
		for (int label : labels) {
			if (label > maxLabel) {
				maxLabel = label;
			}
		}
		this.numClasses = Math.max(2, maxLabel + 1);
		int featuresPerSplit = Math.max(1, (int) Math.round(featureSampleRatio * featureCount));
		
		this.trees = new ArrayList<>(numTrees);
		for (int treeIndex = 0; treeIndex < numTrees; treeIndex++) {
			DecisionTree tree = new DecisionTree(maxDepth, minSamplesSplit, featuresPerSplit);
			double[][] bootstrappedData = new double[data.length][featureCount];
			int[] bootstrappedLabels = new int[labels.length];
			
			for (int rowIndex = 0; rowIndex < data.length; rowIndex++) {
				int randomSampleIndex = random.nextInt(data.length);
				double[] copiedFeatures = new double[featureCount];
				System.arraycopy(data[randomSampleIndex], 0, copiedFeatures, 0, featureCount);
				bootstrappedData[rowIndex] = copiedFeatures;
				bootstrappedLabels[rowIndex] = labels[randomSampleIndex];
			}
			tree.fit(bootstrappedData, bootstrappedLabels);
			trees.add(tree);
		}
	}

	/**
	 * Predicts by majority vote across all trees in the forest.
	 */
	@Override
	public int predictOne(double[] digitArray) {
		if (trees == null || trees.isEmpty()) {
			throw new IllegalStateException("RandomForest has not been trained");
		}
		int[] votes = new int[numClasses];
		for (DecisionTree tree : trees) {
			int prediction = tree.predict(digitArray);
			if (prediction >= 0 && prediction < votes.length) {
				votes[prediction]++;
			}
		}
		int bestLabel = 0;
		for (int label = 1; label < votes.length; label++) {
			if (votes[label] > votes[bestLabel]) {
				bestLabel = label;
			}
		}
		return bestLabel;
	}
	
	/**
	 * Individual decision tree that recursively partitions data using Gini impurity.
	 */
	private final class DecisionTree {
		private final int maxDepth;        // Maximum tree depth
		private final int minSamplesSplit; // Minimum samples to attempt a split
		private final int featuresPerSplit;// Number of features to consider at each split
		private Node root;                 // Root node of the trained tree
		
		private DecisionTree(int maxDepth, int minSamplesSplit, int featuresPerSplit) {
			this.maxDepth = maxDepth;
			this.minSamplesSplit = minSamplesSplit;
			this.featuresPerSplit = featuresPerSplit;
		}
		
		/**
		 * Builds the tree recursively from the training data.
		 */
		private void fit(double[][] data, int[] labels) {
			int[] sampleIndices = new int[data.length];
			for (int dataIndex = 0; dataIndex < data.length; dataIndex++) {
				sampleIndices[dataIndex] = dataIndex;
			}
			this.root = buildNode(data, labels, sampleIndices, 0);
		}
		
		/**
		 * Traverses the tree to predict the class for a single sample.
		 */
		private int predict(double[] features) {
			Node node = root;
			while (node != null && !node.isLeaf) {
				if (features.length <= node.featureIndex) {
					// Safety fallback if feature dimension mismatches training data
					break;
				}
				if (features[node.featureIndex] <= node.threshold) {
					node = node.left != null ? node.left : node.right;
				} else {
					node = node.right != null ? node.right : node.left;
				}
			}
			return node != null ? node.predictedLabel : 0;
		}
		
		/**
		 * Recursively builds a tree node, splitting until stopping criteria are met.
		 */
		private Node buildNode(double[][] data, int[] labels, int[] indices, int depth) {
			Node node = new Node();
			if (indices.length == 0) {
				node.isLeaf = true;
				node.predictedLabel = 0;
				return node;
			}
			int majorityLabel = majorityLabel(labels, indices);
			node.predictedLabel = majorityLabel;
			
			if (depth >= maxDepth || indices.length < minSamplesSplit || isPure(labels, indices)) {
				node.isLeaf = true;
				return node;
			}
			
			Split split = findBestSplit(data, labels, indices);
			if (split == null) {
				node.isLeaf = true;
				return node;
			}
			
			int[][] partitions = partitionIndices(data, indices, split.featureIndex, split.threshold);
			if (partitions[0].length == 0 || partitions[1].length == 0) {
				node.isLeaf = true;
				return node;
			}
			
			node.featureIndex = split.featureIndex;
			node.threshold = split.threshold;
			node.left = buildNode(data, labels, partitions[0], depth + 1);
			node.right = buildNode(data, labels, partitions[1], depth + 1);
			return node;
		}
		
		/**
		 * Searches for the best feature/threshold split by evaluating Gini impurity.
		 */
		private Split findBestSplit(double[][] data, int[] labels, int[] indices) {
			int featureCount = data[0].length;
			int actualFeatureSample = Math.min(featuresPerSplit, featureCount);
			int[] candidateFeatures = shuffledFeatureSubset(featureCount, actualFeatureSample);
			
			Split bestSplit = null;
			double bestImpurity = Double.POSITIVE_INFINITY;
			for (int feature : candidateFeatures) {
				double[] thresholds = candidateThresholds(data, indices, feature);
				for (double threshold : thresholds) {
					double impurity = evaluateSplit(data, labels, indices, feature, threshold);
					if (impurity < bestImpurity) {
						bestImpurity = impurity;
						bestSplit = new Split(feature, threshold);
					}
				}
			}
			return bestSplit;
		}
		
		/**
		 * Computes weighted Gini impurity for a candidate split.
		 */
		private double evaluateSplit(double[][] data, int[] labels, int[] indices, int featureIndex, double threshold) {
			int[] leftCounts = new int[numClasses];
			int[] rightCounts = new int[numClasses];
			int leftSize = 0;
			for (int idx : indices) {
				if (data[idx][featureIndex] <= threshold) {
					leftCounts[labels[idx]]++;
					leftSize++;
				} else {
					rightCounts[labels[idx]]++;
				}
			}
			int rightSize = indices.length - leftSize;
			if (leftSize == 0 || rightSize == 0) {
				return Double.POSITIVE_INFINITY;
			}
			double leftGini = gini(leftCounts, leftSize);
			double rightGini = gini(rightCounts, rightSize);
			return (leftSize * leftGini + rightSize * rightGini) / indices.length;
		}
		
		/**
		 * Splits sample indices into left/right partitions based on a threshold.
		 */
		private int[][] partitionIndices(double[][] data, int[] indices, int featureIndex, double threshold) {
			int leftPartitionSize = 0;
			for (int sampleIndex : indices) {
				if (data[sampleIndex][featureIndex] <= threshold) {
					leftPartitionSize++;
				}
			}
			int[] leftPartition = new int[leftPartitionSize];
			int[] rightPartition = new int[indices.length - leftPartitionSize];
			int leftWriteIndex = 0;
			int rightWriteIndex = 0;
			for (int sampleIndex : indices) {
				if (data[sampleIndex][featureIndex] <= threshold) {
					leftPartition[leftWriteIndex++] = sampleIndex;
				} else {
					rightPartition[rightWriteIndex++] = sampleIndex;
				}
			}
			return new int[][] { leftPartition, rightPartition };
		}
		
		/**
		 * Returns true if all samples in the subset share the same label.
		 */
		private boolean isPure(int[] labels, int[] indices) {
			int first = labels[indices[0]];
			for (int idx : indices) {
				if (labels[idx] != first) {
					return false;
				}
			}
			return true;
		}
		
		/**
		 * Returns the most frequent label among the given sample indices.
		 */
		private int majorityLabel(int[] labels, int[] indices) {
			int[] counts = new int[numClasses];
			for (int idx : indices) {
				counts[labels[idx]]++;
			}
			int bestLabel = 0;
			for (int label = 1; label < counts.length; label++) {
				if (counts[label] > counts[bestLabel]) {
					bestLabel = label;
				}
			}
			return bestLabel;
		}
		
		/**
		 * Computes Gini impurity: 1 - sum(p_i^2) where p_i is class proportion.
		 */
		private double gini(int[] counts, int total) {
			if (total == 0) return 0.0;
			double sum = 0;
			for (int count : counts) {
				double prob = count / (double) total;
				sum += prob * prob;
			}
			return 1.0 - sum;
		}
		
		/**
		 * Generates evenly-spaced candidate thresholds between min and max feature values.
		 */
		private double[] candidateThresholds(double[][] data, int[] indices, int featureIndex) {
			double minValue = Double.POSITIVE_INFINITY;
			double maxValue = Double.NEGATIVE_INFINITY;
			for (int sampleIndex : indices) {
				double featureValue = data[sampleIndex][featureIndex];
				if (featureValue < minValue) {
					minValue = featureValue;
				}
				if (featureValue > maxValue) {
					maxValue = featureValue;
				}
			}
			if (minValue == maxValue) {
				return new double[0];
			}
			int thresholdCount = Math.max(1, Math.min(10, indices.length));
			double[] thresholds = new double[thresholdCount];
			double stepSize = (maxValue - minValue) / (thresholdCount + 1);
			for (int thresholdIndex = 0; thresholdIndex < thresholdCount; thresholdIndex++) {
				thresholds[thresholdIndex] = minValue + (thresholdIndex + 1) * stepSize;
			}
			return thresholds;
		}
		
		/**
		 * Returns a random subset of feature indices using Fisher-Yates shuffle.
		 */
		private int[] shuffledFeatureSubset(int featureCount, int selectionCount) {
			int[] featureIndices = new int[featureCount];
			for (int initIndex = 0; initIndex < featureCount; initIndex++) {
				featureIndices[initIndex] = initIndex;
			}
			for (int shuffleIndex = featureCount - 1; shuffleIndex > 0; shuffleIndex--) {
				int swapTargetIndex = random.nextInt(shuffleIndex + 1);
				int tempValue = featureIndices[shuffleIndex];
				featureIndices[shuffleIndex] = featureIndices[swapTargetIndex];
				featureIndices[swapTargetIndex] = tempValue;
			}
			int[] selectedSubset = new int[selectionCount];
			System.arraycopy(featureIndices, 0, selectedSubset, 0, selectionCount);
			return selectedSubset;
		}
	}
	
	// Minimal tree node describing the split predicate and cached prediction for leafs.
	private static final class Node {
		private boolean isLeaf;
		private int featureIndex;
		private double threshold;
		private int predictedLabel;
		private Node left;
		private Node right;
	}
	
	// Simple struct representing the best feature/threshold pair for a candidate split.
	private static final class Split {
		private final int featureIndex;
		private final double threshold;
		
		private Split(int featureIndex, double threshold) {
			this.featureIndex = featureIndex;
			this.threshold = threshold;
		}
	}
}
