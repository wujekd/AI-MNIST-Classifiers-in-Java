/*
 * Dense multi-layer perceptron tailored for MNIST 8x8 digits. Supports configurable hidden layer
 * counts, neuron widths, learning rate, batch size, and epochs. Implements manual forward/backward
 * propagation with sigmoid hidden units and softmax outputs plus detailed metric tracking so sweeps
 * can study convergence behaviour over time.
 */
package digit_classification.models;

import java.util.ArrayList;


// TODO: check code for hardcoded vaues and move to constants

import digit_classification.Classifier;
import digit_classification.data.Dataset;

/**
 * 		▗▖  ▗▖▗▖   ▗▄▄▖ 
 *		▐▛▚▞▜▌▐▌   ▐▌ ▐▌
 *		▐▌  ▐▌▐▌   ▐▛▀▘ 
 *		▐▌  ▐▌▐▙▄▄▖▐▌   
 *
 * 
 * A neural network with sigmoid hidden layers, a softmax output
 * and flexible batch size allowing full-batch, mini-batch or stochastic gradient descent.
 */
public class MLP implements Classifier {
	
	// Constants
	final int ALL_LAYERS_COUNT;                     // hidden layers + output + input
	final int OUTPUT_LAYER_PARAMETER_COUNT = 10;    // output layer size - 10 MNIST digits 0-9
	final int OUTPUT_LAYER_INDEX;                   // hidden layer count + 1
	
	
	// Training / validation data that already contains the bias column.
	private double[][] trainingFeaturesWithBias;
	private double[][] trainingLabelsOneHot;
	private double[][] validationFeaturesWithBias;
	private double[][] validationLabelsOneHot;

	// Architecture and optimization hyperparameters.
	private int hiddenLayerCount;
	private int neuronsPerHiddenLayer;
	private int trainingSampleCount;
	private int[] layerSizes;
	private double learningRate;
	private int trainingBatchSize;
	private int epochCount;

	// Learned parameters and cached activations.
	private ArrayList<double[][]> weightMatrices;
	private double[][] networkOutput;
	private double[][][] layerActivations;

	// Metric tracking for future analysis.
	private ArrayList<Double> epochTrainingLossHistory;
	private ArrayList<Double> epochTrainingAccuracyHistory;
	private ArrayList<Double> epochValidationLossHistory;
	private ArrayList<Double> epochValidationAccuracyHistory;
	private ArrayList<Double> epochTrainingTimeSeconds;
	private ArrayList<Double> totalRunTimeSeconds;
	private ArrayList<ArrayList<Double>> metricGroups;


	/**
	 * Builds an MLP with explicit hyperparameters.
	 */
	public MLP(int hiddenLayerCount, int neuronsPerHiddenLayer, double learningRate, int trainingBatchSize, int epochCount) {
		this.ALL_LAYERS_COUNT = hiddenLayerCount + 2;
		this.OUTPUT_LAYER_INDEX = hiddenLayerCount + 1;
		
		this.hiddenLayerCount = hiddenLayerCount;
		this.neuronsPerHiddenLayer = neuronsPerHiddenLayer;
		this.learningRate = learningRate;
		this.trainingBatchSize = trainingBatchSize;
		this.epochCount = epochCount;

		epochTrainingLossHistory = new ArrayList<>();       // Tracks loss per epoch during training.
		epochTrainingAccuracyHistory = new ArrayList<>();   // Tracks training accuracy per epoch.
		epochValidationLossHistory = new ArrayList<>();     // Reserved for validation loss if/when added.
		epochValidationAccuracyHistory = new ArrayList<>(); // Reserved for validation accuracy if/when added.
		epochTrainingTimeSeconds = new ArrayList<>();       // Records epoch durations (seconds).
		totalRunTimeSeconds = new ArrayList<>();            // Placeholder for cumulative runtime tracking.

		metricGroups = new ArrayList<>(); // Allows iterating over all metric lists collectively if needed.
		metricGroups.add(epochTrainingLossHistory);
		metricGroups.add(epochTrainingAccuracyHistory);
		metricGroups.add(epochValidationLossHistory);
		metricGroups.add(epochValidationAccuracyHistory);
		metricGroups.add(epochTrainingTimeSeconds);
		metricGroups.add(totalRunTimeSeconds);
	}

	/**
	 * Trains the network using the provided dataset.
	 */
	@Override
	public void fit(Dataset trainingDataset) {
		int effectiveBatchSize = trainingBatchSize;
		int totalEpochs = this.epochCount;
		double[][] rawTrainingFeatures = trainingDataset.data;  // Original feature matrix without bias column.

		// Lazily initialize network structures so repeated calls reuse existing weights/architecture.
		if (this.weightMatrices == null) {
			this.trainingSampleCount = rawTrainingFeatures.length;                // total samples available
			this.trainingFeaturesWithBias = addBiasColumn(rawTrainingFeatures);   // append bias unit to inputs
			this.trainingLabelsOneHot = oneHotEncode(trainingDataset.labels);     // convert labels to one-hot vectors

			this.layerSizes = new int[ALL_LAYERS_COUNT];
			layerSizes[0] = this.trainingFeaturesWithBias[0].length;
			for (int hiddenLayerIndex = 1; hiddenLayerIndex <= hiddenLayerCount; hiddenLayerIndex++) {
				layerSizes[hiddenLayerIndex] = neuronsPerHiddenLayer;
			}
			layerSizes[hiddenLayerCount + 1] = OUTPUT_LAYER_PARAMETER_COUNT;

			layerActivations = new double[ALL_LAYERS_COUNT][][];
			initWeights();
		}

		for (int epochIndex = 0; epochIndex < totalEpochs; epochIndex++) {
			// Measure time for this epoch.
			long epochStartMillis = System.currentTimeMillis();

			// Full pass over training data broken into mini-batches.
			int totalBatches = trainingSampleCount / effectiveBatchSize;
			double[] epochMetrics = trainSingleEpoch(rawTrainingFeatures, effectiveBatchSize, totalBatches);

			// Store metrics for later inspection and print a summary line.
			recordEpochMetrics(epochIndex, epochStartMillis, epochMetrics[0], epochMetrics[1]);
		}
	}

	/**
	 * Performs all mini-batch iterations for a single epoch, returning averaged metrics.
	 */
	private double[] trainSingleEpoch(double[][] rawTrainingFeatures, int effectiveBatchSize, int totalBatches) {
		double accumulatedLoss = 0.0;
		double accumulatedAccuracy = 0.0;

		for (int batchIndex = 0; batchIndex < totalBatches; batchIndex++) {
			// Build the mini-batch feature and label matrices.
			double[][] batchFeatures = new double[effectiveBatchSize][rawTrainingFeatures[0].length]; // Mini-batch feature matrix.
			double[][] batchLabels = new double[effectiveBatchSize][10]; // Matching one-hot labels for the batch.

			for (int sampleOffset = 0; sampleOffset < effectiveBatchSize; sampleOffset++) {
				int absoluteSampleIndex = batchIndex * effectiveBatchSize + sampleOffset;
				System.arraycopy(this.trainingFeaturesWithBias[absoluteSampleIndex], 0, batchFeatures[sampleOffset], 0, rawTrainingFeatures[0].length);
				System.arraycopy(this.trainingLabelsOneHot[absoluteSampleIndex], 0, batchLabels[sampleOffset], 0, 10);
			}

			// Execute the forward pass for the current mini-batch.
			initLayers(effectiveBatchSize);
			feedForward(batchFeatures);

			// Accumulate metrics so they can be averaged after the epoch.
			accumulatedLoss += loss(layerActivations[hiddenLayerCount + 1], batchLabels);
			accumulatedAccuracy += accuracy(toCategorical(layerActivations[hiddenLayerCount + 1]), batchLabels);

			// Update the parameters through backpropagation.
			backProp(batchLabels);
		}
		return new double[] { accumulatedLoss / totalBatches, accumulatedAccuracy / totalBatches }; // [0]=avg loss, [1]=avg acc
	}

	/**
	 * Records loss/accuracy history, captures epoch duration, and prints a summary line for monitoring.
	 */
	private void recordEpochMetrics(int epochIndex, long epochStartMillis, double averageEpochLoss, double averageEpochAccuracy) {
		epochTrainingLossHistory.add(averageEpochLoss);
		epochTrainingAccuracyHistory.add(averageEpochAccuracy);

		double epochDurationSeconds = (System.currentTimeMillis() - epochStartMillis) / 1000.0;
		epochTrainingTimeSeconds.add(epochDurationSeconds);

		System.out.printf("Epoch %d: loss = %.3f | acc = %.3f | train_time = %.3f%n",
				epochIndex + 1, averageEpochLoss, averageEpochAccuracy, epochDurationSeconds);
	}

	/**
	 * Predicts labels for an entire dataset.
	 */
	@Override
	public int[] predictAll(double[][] datasetWithoutBias) {
		double[][] datasetWithBias = addBiasColumn(datasetWithoutBias); // Ensure inference matches training input dimensionality.
		int[] predictions = new int[datasetWithoutBias.length]; // Holds final predicted class ids per sample.
		int inferenceBatchSize = 32; // Use a moderate batch to reuse existing infrastructure.
		int totalBatches = (int) Math.ceil(datasetWithoutBias.length / (double) inferenceBatchSize);

		for (int batchIndex = 0; batchIndex < totalBatches; batchIndex++) {
			int currentBatchSize = Math.min(inferenceBatchSize, datasetWithoutBias.length - batchIndex * inferenceBatchSize);
			double[][] batchFeatures = new double[currentBatchSize][datasetWithBias[0].length];

			// Copy the features for the active batch into a contiguous matrix.
			for (int sampleOffset = 0; sampleOffset < currentBatchSize; sampleOffset++) {
				int absoluteSampleIndex = batchIndex * inferenceBatchSize + sampleOffset;
				System.arraycopy(datasetWithBias[absoluteSampleIndex], 0, batchFeatures[sampleOffset], 0, datasetWithBias[0].length);
			}

		// Run the forward pass for inference and decode the class with max probability.
		initLayers(currentBatchSize);
		feedForward(batchFeatures);

			double[][] batchOutput = layerActivations[hiddenLayerCount + 1];
			for (int sampleOffset = 0; sampleOffset < currentBatchSize; sampleOffset++) {
				int absoluteSampleIndex = batchIndex * inferenceBatchSize + sampleOffset;
				int bestClassIndex = 0;
				double bestProbability = batchOutput[sampleOffset][0];
				for (int classIndex = 1; classIndex < batchOutput[sampleOffset].length; classIndex++) {
					if (batchOutput[sampleOffset][classIndex] > bestProbability) {
						bestProbability = batchOutput[sampleOffset][classIndex];
						bestClassIndex = classIndex;
					}
				}
				predictions[absoluteSampleIndex] = bestClassIndex;
			}
		}
		return predictions;
	}

	/**
	 * Predicts the label for a single sample by reusing the batch API.
	 */
	@Override
	public int predictOne(double[] featureVector) {
		double[][] singleBatch = new double[1][];
		singleBatch[0] = featureVector;
		return predictAll(singleBatch)[0];
	}

	/**
	 * Allocates activation buffers for a specific batch size.
	 */
	private void initLayers(int batchSizeForAllocation) {
		for (int layerIndex = 0; layerIndex < hiddenLayerCount + 2; layerIndex++) {
			layerActivations[layerIndex] = new double[batchSizeForAllocation][layerSizes[layerIndex]];
		}
	}

	/**
	 * Initializes each weight matrix using Xavier / Glorot initialization.
	 */
	private void initWeights() {
		weightMatrices = new ArrayList<>();
		for (int layerIndex = 0; layerIndex < layerSizes.length - 1; layerIndex++) {
			int currentLayerWidth = layerSizes[layerIndex];
			int nextLayerWidth = layerSizes[layerIndex + 1];
			double initializationLimit = Math.sqrt(6.0 / (currentLayerWidth + nextLayerWidth));   // !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! NO 6
			double[][] layerWeights = new double[currentLayerWidth][nextLayerWidth];
			for (int sourceNeuronIndex = 0; sourceNeuronIndex < currentLayerWidth; sourceNeuronIndex++) {
				for (int targetNeuronIndex = 0; targetNeuronIndex < nextLayerWidth; targetNeuronIndex++) {
					layerWeights[sourceNeuronIndex][targetNeuronIndex] = (Math.random() * 2 * initializationLimit) - initializationLimit;
				}
			}
			weightMatrices.add(layerWeights);
			System.out.println("Initialized weights " + layerIndex + ": " + currentLayerWidth + " x " + nextLayerWidth);
		}
	}

	/**
	 * Adds a bias column (all ones) to a feature matrix.
	 */
	private double[][] addBiasColumn(double[][] sourceFeatures) {
		double[][] featuresWithBias = new double[sourceFeatures.length][sourceFeatures[0].length + 1];
		for (int sampleIndex = 0; sampleIndex < sourceFeatures.length; sampleIndex++) {
			for (int featureIndex = 0; featureIndex < sourceFeatures[0].length; featureIndex++) {
				featuresWithBias[sampleIndex][featureIndex] = sourceFeatures[sampleIndex][featureIndex];
			}
			featuresWithBias[sampleIndex][sourceFeatures[0].length] = 1.0;
		}
		return featuresWithBias;
	}

	/**
	 * Converts scalar digit labels into one-hot representation.
	 */
	private double[][] oneHotEncode(int[] labels) {
		double[][] encodedLabels = new double[labels.length][10];
		for (int sampleIndex = 0; sampleIndex < labels.length; sampleIndex++) {
			encodedLabels[sampleIndex][labels[sampleIndex]] = 1.0;
		}
		return encodedLabels;
	}

	/**
	 * Sigmoid activation for a scalar.
	 */
	private double sigmoid(double value) {
		return 1.0 / (1.0 + Math.exp(-value));     // !!!!!!!!!!!! hard value
	}

	/**
	 * Sigmoid activation for a matrix.
	 */
	private double[][] sigmoid(double[][] sourceMatrix) {
		double[][] activatedMatrix = new double[sourceMatrix.length][sourceMatrix[0].length];
		for (int rowIndex = 0; rowIndex < sourceMatrix.length; rowIndex++) {
			for (int columnIndex = 0; columnIndex < sourceMatrix[0].length; columnIndex++) {
				activatedMatrix[rowIndex][columnIndex] = sigmoid(sourceMatrix[rowIndex][columnIndex]);
			}
		}
		return activatedMatrix;
	}

	/**
	 * Softmax activation applied row-wise.
	 */
	private double[][] softmax(double[][] sourceMatrix) {
		double[][] activatedMatrix = new double[sourceMatrix.length][sourceMatrix[0].length];
		for (int rowIndex = 0; rowIndex < sourceMatrix.length; rowIndex++) {
			double rowMax = sourceMatrix[rowIndex][0];
			for (int columnIndex = 1; columnIndex < sourceMatrix[rowIndex].length; columnIndex++) {
				if (sourceMatrix[rowIndex][columnIndex] > rowMax) {
					rowMax = sourceMatrix[rowIndex][columnIndex];
				}
			}
			double exponentSum = 0.0;
			for (int columnIndex = 0; columnIndex < sourceMatrix[rowIndex].length; columnIndex++) {
				activatedMatrix[rowIndex][columnIndex] = Math.exp(sourceMatrix[rowIndex][columnIndex] - rowMax);
				exponentSum += activatedMatrix[rowIndex][columnIndex];
			}
			for (int columnIndex = 0; columnIndex < sourceMatrix[rowIndex].length; columnIndex++) {
				activatedMatrix[rowIndex][columnIndex] /= exponentSum;
			}
		}
		return activatedMatrix;
	}

	/**
	 * Cross-entropy loss between predictions and labels.
	 */
	private double loss(double[][] predictedProbabilities, double[][] labelsOneHot) {
		double cumulativeLoss = 0.0;
		for (int sampleIndex = 0; sampleIndex < labelsOneHot.length; sampleIndex++) {
			for (int classIndex = 0; classIndex < labelsOneHot[0].length; classIndex++) {
				if (labelsOneHot[sampleIndex][classIndex] > 0) {
					// Each term penalizes incorrect predictions logarithmically.
					cumulativeLoss += -labelsOneHot[sampleIndex][classIndex] * Math.log(predictedProbabilities[sampleIndex][classIndex]);
				}
			}
		}
		return cumulativeLoss / labelsOneHot.length;
	}

	/**
	 * Compares categorical predictions with one-hot labels.
	 */
	private double accuracy(double[][] predictedOneHot, double[][] labelsOneHot) {
		int correctPredictions = 0;
		for (int sampleIndex = 0; sampleIndex < labelsOneHot.length; sampleIndex++) {
			boolean matches = true;
			for (int classIndex = 0; classIndex < labelsOneHot[0].length; classIndex++) {
				if (predictedOneHot[sampleIndex][classIndex] != labelsOneHot[sampleIndex][classIndex]) {
					matches = false;
					break;
				}
			}
			if (matches) {
				correctPredictions++;
			}
		}
		return (double) correctPredictions / labelsOneHot.length;
	}

	/**
	 * Derivative of the sigmoid function for a scalar.
	 */
	private double sigmoidPrime(double activationValue) {
		double sigmoidValue = sigmoid(activationValue);
		return sigmoidValue * (1.0 - sigmoidValue);
	}

	/**
	 * Converts a probability distribution into one-hot predictions.
	 */
	private double[][] toCategorical(double[][] probabilityMatrix) {
		double[][] categoricalMatrix = new double[probabilityMatrix.length][probabilityMatrix[0].length];
		for (int sampleIndex = 0; sampleIndex < probabilityMatrix.length; sampleIndex++) {
			int bestClassIndex = 0;
			double bestProbability = probabilityMatrix[sampleIndex][0];
			for (int classIndex = 1; classIndex < probabilityMatrix[sampleIndex].length; classIndex++) {
				if (probabilityMatrix[sampleIndex][classIndex] > bestProbability) {
					bestProbability = probabilityMatrix[sampleIndex][classIndex];
					bestClassIndex = classIndex;
				}
			}
			categoricalMatrix[sampleIndex][bestClassIndex] = 1.0;
		}
		return categoricalMatrix;
	}

	/**
	 * Runs a forward pass and stores activations for each layer.
	 */
	private void feedForward(double[][] batchFeatures) {
		layerActivations[0] = batchFeatures;
		double[][] currentActivations = batchFeatures;
		for (int layerIndex = 0; layerIndex < weightMatrices.size(); layerIndex++) {
			// Multiply the activations by the weights to obtain weighted sums for this layer.
			double[][] weightedSum = new double[currentActivations.length][weightMatrices.get(layerIndex)[0].length];
			for (int sampleIndex = 0; sampleIndex < currentActivations.length; sampleIndex++) {
				for (int targetIndex = 0; targetIndex < weightMatrices.get(layerIndex)[0].length; targetIndex++) {
					double activationSum = 0.0;
					for (int sourceIndex = 0; sourceIndex < currentActivations[0].length; sourceIndex++) {
						// This accumulation is effectively the dot-product of inputs and weights for neuron targetIndex.
						activationSum += currentActivations[sampleIndex][sourceIndex] * weightMatrices.get(layerIndex)[sourceIndex][targetIndex];
					}
					weightedSum[sampleIndex][targetIndex] = activationSum;
				}
			}

			if (layerIndex < weightMatrices.size() - 1) {
				currentActivations = sigmoid(weightedSum);
			} else {
				currentActivations = softmax(weightedSum);
			}
			// Cache the activations so backpropagation can reuse them.
			layerActivations[layerIndex + 1] = currentActivations;
		}
		networkOutput = layerActivations[layerActivations.length - 1];
	}

	/**
	 * Performs backpropagation and updates the weight matrices.
	 */
	private void backProp(double[][] batchLabels) {
		// Compute the output layer error (prediction minus target) scaled by activation derivative.
		double[][] delta = new double[batchLabels.length][batchLabels[0].length]; // Stores ∂Loss/∂z for the output layer.
		for (int sampleIndex = 0; sampleIndex < batchLabels.length; sampleIndex++) {
			for (int classIndex = 0; classIndex < batchLabels[0].length; classIndex++) {
				delta[sampleIndex][classIndex] = (layerActivations[hiddenLayerCount + 1][sampleIndex][classIndex] - batchLabels[sampleIndex][classIndex])
						* sigmoidPrime(layerActivations[hiddenLayerCount + 1][sampleIndex][classIndex]);
			}
		}
		// Iterate backward through the layers, updating weights and propagating deltas.
		for (int layerIndex = hiddenLayerCount; layerIndex >= 0; layerIndex--) {
			delta = updateLayerWeights(layerIndex, delta, batchLabels);
		}
	}

	/**
	 * Updates one layer's weight matrix and returns the error signal to pass to the previous layer.
	 *
	 * @param layerIndex index of the current layer being updated
	 * @param currentDelta error signal for the current layer's outputs
	 * @param batchLabels labels for the current mini-batch (used for averaging)
	 * @return the propagated delta for the previous layer, or {@code null} when there is none
	 */
	private double[][] updateLayerWeights(int layerIndex, double[][] currentDelta, double[][] batchLabels) {
		double[][] weightMatrix = weightMatrices.get(layerIndex);
		int rowCount = weightMatrix.length;
		int columnCount = weightMatrix[0].length;

		double[][] weightGradients = new double[rowCount][columnCount]; // Aggregate gradients for every weight in this layer.
		for (int sourceIndex = 0; sourceIndex < rowCount; sourceIndex++) {
			for (int targetIndex = 0; targetIndex < columnCount; targetIndex++) {
				double gradientSum = 0.0;
				// Accumulate gradients across the batch to obtain the mean gradient.
				for (int sampleIndex = 0; sampleIndex < batchLabels.length; sampleIndex++) {
					if (sourceIndex < layerActivations[layerIndex][sampleIndex].length && targetIndex < currentDelta[sampleIndex].length) {
						gradientSum += layerActivations[layerIndex][sampleIndex][sourceIndex] * currentDelta[sampleIndex][targetIndex];
					}
				}
				weightGradients[sourceIndex][targetIndex] = gradientSum / batchLabels.length;
			}
		}

		for (int sourceIndex = 0; sourceIndex < rowCount; sourceIndex++) {
			for (int targetIndex = 0; targetIndex < columnCount; targetIndex++) {
				weightMatrix[sourceIndex][targetIndex] -= learningRate * weightGradients[sourceIndex][targetIndex];
			}
		}

		if (layerIndex > 0) {
			// Propagate the delta backwards to the previous layer using the updated weights.
			int previousLayerWidth = layerActivations[layerIndex - 1][0].length;
			double[][] newDelta = new double[batchLabels.length][previousLayerWidth]; // Next error signal for the previous layer.
			for (int sampleIndex = 0; sampleIndex < batchLabels.length; sampleIndex++) {
				for (int previousNeuronIndex = 0; previousNeuronIndex < previousLayerWidth; previousNeuronIndex++) {
					double propagatedSum = 0.0;
					for (int deltaIndex = 0; deltaIndex < currentDelta[0].length; deltaIndex++) {
						if (previousNeuronIndex < weightMatrix.length) {
							// Error contribution flowing backward from downstream neuron deltaIndex.
							propagatedSum += weightMatrix[previousNeuronIndex][deltaIndex] * currentDelta[sampleIndex][deltaIndex];
						}
					}
					newDelta[sampleIndex][previousNeuronIndex] = propagatedSum * sigmoidPrime(layerActivations[layerIndex - 1][sampleIndex][previousNeuronIndex]);
				}
			}
			return newDelta;
		}
		return null;
	}
}
