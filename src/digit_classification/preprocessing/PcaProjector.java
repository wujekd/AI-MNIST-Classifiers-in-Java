package digit_classification.preprocessing;

import digit_classification.data.Dataset;

/**
 * Simple PCA preprocessor that learns a projection from a supplied {@link Dataset} and can then
 * project any compatible dataset down to the requested dimensionality. Mirrors the ergonomics of
 * {@link SlidingWindowAugmenter} so callers can compose preprocessing steps prior to invoking
 * {@code Evaluator.runSweep}.
 */
public final class PcaProjector {

	// Configuration
	private final int targetDimensions;  // Number of principal components to retain
	private final boolean whiten;        // Whether to scale projections by eigenvalue variance

	// Learned projection basis
	private double[] meanVector;         // Per-feature means subtracted during projection
	private double[][] components;       // Principal component vectors (eigenvectors)
	private double[] eigenValues;        // Variance explained by each component
	private int originalDimension;       // Input dimensionality the projector was fitted on
	private boolean fitted;              // True once fit() has been called

	public PcaProjector(int targetDimensions) {
		this(targetDimensions, false);
	}

	public PcaProjector(int targetDimensions, boolean whiten) {
		if (targetDimensions <= 0) {
			throw new IllegalArgumentException("Target dimensionality must be positive.");
		}
		this.targetDimensions = targetDimensions;
		this.whiten = whiten;
	}

	/**
	 * Learns the PCA projection using the supplied dataset.
	 */
	public void fit(Dataset dataset) {
		if (dataset == null || dataset.data == null || dataset.data.length == 0) {
			throw new IllegalArgumentException("Dataset must contain at least one sample.");
		}
		fit(dataset.data);
	}

	/**
	 * Projects the dataset using the previously learned PCA basis.
	 */
	public Dataset transform(Dataset dataset) {
		if (dataset == null || dataset.data == null) {
			throw new IllegalArgumentException("Dataset cannot be null.");
		}
		double[][] transformed = transform(dataset.data);
		return new Dataset(transformed, dataset.labels);
	}

	/**
	 * Convenience that fits on the dataset and immediately returns the projected copy.
	 */
	public Dataset fitAndTransform(Dataset dataset) {
		fit(dataset);
		return transform(dataset);
	}

	private void fit(double[][] data) {
		int sampleCount = data.length;
		int featureDimension = data[0].length;
		if (sampleCount < 2) {
			throw new IllegalArgumentException("PCA requires at least two samples.");
		}
		originalDimension = featureDimension;
		meanVector = new double[featureDimension];
		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			double[] row = data[sampleIndex];
			if (row == null || row.length != featureDimension) {
				throw new IllegalArgumentException("All samples must share the same dimensionality.");
			}
			for (int dimensionIndex = 0; dimensionIndex < featureDimension; dimensionIndex++) {
				meanVector[dimensionIndex] += row[dimensionIndex];
			}
		}
		double invSampleCount = 1.0 / sampleCount;
		for (int dimensionIndex = 0; dimensionIndex < featureDimension; dimensionIndex++) {
			meanVector[dimensionIndex] *= invSampleCount;
		}

		double[][] covariance = computeCovariance(data, meanVector);
		computeComponents(covariance);
		fitted = true;
	}

	/**
	 * Computes the sample covariance matrix from mean-centered data.
	 */
	private double[][] computeCovariance(double[][] data, double[] mean) {
		int sampleCount = data.length;
		int featureDimension = mean.length;
		double[][] covarianceMatrix = new double[featureDimension][featureDimension];
		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			double[] centeredSample = new double[featureDimension];
			for (int dimensionIndex = 0; dimensionIndex < featureDimension; dimensionIndex++) {
				centeredSample[dimensionIndex] = data[sampleIndex][dimensionIndex] - mean[dimensionIndex];
			}
			for (int rowIndex = 0; rowIndex < featureDimension; rowIndex++) {
				double centeredRowValue = centeredSample[rowIndex];
				for (int columnIndex = rowIndex; columnIndex < featureDimension; columnIndex++) {
					covarianceMatrix[rowIndex][columnIndex] += centeredRowValue * centeredSample[columnIndex];
				}
			}
		}
		double scale = 1.0 / (sampleCount - 1);
		for (int rowIndex = 0; rowIndex < featureDimension; rowIndex++) {
			for (int columnIndex = rowIndex; columnIndex < featureDimension; columnIndex++) {
				covarianceMatrix[rowIndex][columnIndex] *= scale;
				if (rowIndex != columnIndex) {
					covarianceMatrix[columnIndex][rowIndex] = covarianceMatrix[rowIndex][columnIndex];
				}
			}
		}
		return covarianceMatrix;
	}

	/**
	 * Extracts the top-k eigenvectors from the covariance matrix using power iteration.
	 */
	private void computeComponents(double[][] covariance) {
		int covarianceDimension = covariance.length;
		int componentsToCompute = Math.min(targetDimensions, covarianceDimension);
		double[][] workingMatrix = copyMatrix(covariance);
		double[][] derivedComponents = new double[componentsToCompute][covarianceDimension];
		double[] derivedEigenValues = new double[componentsToCompute];
		int actualComponentCount = 0;
		double[] seedVector = new double[covarianceDimension];
		fillArray(seedVector, 1.0 / Math.sqrt(covarianceDimension));
		for (int componentIndex = 0; componentIndex < componentsToCompute; componentIndex++) {
			double[] eigenVector = powerIteration(workingMatrix, seedVector, 1000, 1e-9);
			double eigenValue = dot(eigenVector, multiply(workingMatrix, eigenVector));
			if (Math.abs(eigenValue) < 1e-12) {
				break;
			}
			derivedComponents[actualComponentCount++] = eigenVector;
			derivedEigenValues[actualComponentCount - 1] = eigenValue;
			deflate(workingMatrix, eigenVector, eigenValue);
		}
		components = copyComponentRows(derivedComponents, actualComponentCount);
		eigenValues = copyArray(derivedEigenValues, actualComponentCount);
	}

	/**
	 * Iteratively finds the dominant eigenvector of a matrix using power iteration.
	 */
	private double[] powerIteration(double[][] matrix, double[] initial, int maxIterations, double tolerance) {
		int vectorDimension = initial.length;
		double[] currentVector = copyArray(initial, vectorDimension);
		normalize(currentVector);
		double[] nextVector = new double[vectorDimension];
		for (int iterationIndex = 0; iterationIndex < maxIterations; iterationIndex++) {
			nextVector = multiply(matrix, currentVector);
			double vectorNorm = norm(nextVector);
			if (vectorNorm == 0.0) {
				currentVector = copyArray(nextVector, vectorDimension);
				break;
			}
			for (int elementIndex = 0; elementIndex < vectorDimension; elementIndex++) {
				nextVector[elementIndex] /= vectorNorm;
			}
			if (distance(currentVector, nextVector) < tolerance) {
				currentVector = copyArray(nextVector, vectorDimension);
				break;
			}
			currentVector = copyArray(nextVector, vectorDimension);
		}
		return currentVector;
	}

	/**
	 * Removes the contribution of a found eigenvector from the matrix to find subsequent components.
	 */
	private void deflate(double[][] matrix, double[] eigenVector, double eigenValue) {
		int vectorDimension = eigenVector.length;
		for (int rowIndex = 0; rowIndex < vectorDimension; rowIndex++) {
			for (int columnIndex = rowIndex; columnIndex < vectorDimension; columnIndex++) {
				double deflationDelta = eigenValue * eigenVector[rowIndex] * eigenVector[columnIndex];
				matrix[rowIndex][columnIndex] -= deflationDelta;
				if (rowIndex != columnIndex) {
					matrix[columnIndex][rowIndex] -= deflationDelta;
				}
			}
		}
	}

	public double[][] transform(double[][] data) {
		if (!fitted) {
			throw new IllegalStateException("Call fit() before transform().");
		}
		if (data == null || data.length == 0) {
			throw new IllegalArgumentException("Data cannot be null or empty.");
		}
		if (data[0].length != originalDimension) {
			throw new IllegalArgumentException("Input dimensionality does not match fitted PCA basis.");
		}
		int sampleCount = data.length;
		int componentCount = components.length;
		double[][] projectedData = new double[sampleCount][componentCount];
		for (int sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
			double[] sampleRow = data[sampleIndex];
			for (int componentIndex = 0; componentIndex < componentCount; componentIndex++) {
				double projectionValue = 0.0;
				double[] basisVector = components[componentIndex];
				for (int dimensionIndex = 0; dimensionIndex < originalDimension; dimensionIndex++) {
					projectionValue += basisVector[dimensionIndex] * (sampleRow[dimensionIndex] - meanVector[dimensionIndex]);
				}
				if (whiten) {
					double eigenValue = eigenValues != null && componentIndex < eigenValues.length ? eigenValues[componentIndex] : 0.0;
					if (eigenValue > 1e-12) {
						projectionValue /= Math.sqrt(eigenValue);
					} else {
						projectionValue = 0.0;
					}
				}
				projectedData[sampleIndex][componentIndex] = projectionValue;
			}
		}
		return projectedData;
	}

	private static double[] multiply(double[][] matrix, double[] vector) {
		int rowCount = matrix.length;
		double[] resultVector = new double[rowCount];
		for (int rowIndex = 0; rowIndex < rowCount; rowIndex++) {
			double elementSum = 0.0;
			double[] matrixRow = matrix[rowIndex];
			for (int columnIndex = 0; columnIndex < matrixRow.length; columnIndex++) {
				elementSum += matrixRow[columnIndex] * vector[columnIndex];
			}
			resultVector[rowIndex] = elementSum;
		}
		return resultVector;
	}

	private static double dot(double[] vectorA, double[] vectorB) {
		double dotProductSum = 0.0;
		for (int elementIndex = 0; elementIndex < vectorA.length; elementIndex++) {
			dotProductSum += vectorA[elementIndex] * vectorB[elementIndex];
		}
		return dotProductSum;
	}

	private static double norm(double[] vector) {
		return Math.sqrt(dot(vector, vector));
	}

	private static double distance(double[] vectorA, double[] vectorB) {
		double squaredDistanceSum = 0.0;
		for (int elementIndex = 0; elementIndex < vectorA.length; elementIndex++) {
			double difference = vectorA[elementIndex] - vectorB[elementIndex];
			squaredDistanceSum += difference * difference;
		}
		return Math.sqrt(squaredDistanceSum);
	}

	private static void normalize(double[] vector) {
		double vectorNorm = norm(vector);
		if (vectorNorm == 0.0) {
			return;
		}
		for (int elementIndex = 0; elementIndex < vector.length; elementIndex++) {
			vector[elementIndex] /= vectorNorm;
		}
	}

	private static double[][] copyMatrix(double[][] matrix) {
		double[][] matrixCopy = new double[matrix.length][];
		for (int rowIndex = 0; rowIndex < matrix.length; rowIndex++) {
			double[] sourceRow = matrix[rowIndex];
			double[] copiedRow = new double[sourceRow.length];
			for (int columnIndex = 0; columnIndex < sourceRow.length; columnIndex++) {
				copiedRow[columnIndex] = sourceRow[columnIndex];
			}
			matrixCopy[rowIndex] = copiedRow;
		}
		return matrixCopy;
	}

	private static void fillArray(double[] array, double value) {
		for (int elementIndex = 0; elementIndex < array.length; elementIndex++) {
			array[elementIndex] = value;
		}
	}

	private static double[] copyArray(double[] source, int length) {
		double[] arrayCopy = new double[length];
		for (int elementIndex = 0; elementIndex < length && elementIndex < source.length; elementIndex++) {
			arrayCopy[elementIndex] = source[elementIndex];
		}
		return arrayCopy;
	}

	private static double[][] copyComponentRows(double[][] source, int rowCount) {
		double[][] componentSubset = new double[rowCount][];
		for (int rowIndex = 0; rowIndex < rowCount; rowIndex++) {
			double[] sourceRow = source[rowIndex];
			double[] copiedRow = new double[sourceRow.length];
			for (int columnIndex = 0; columnIndex < sourceRow.length; columnIndex++) {
				copiedRow[columnIndex] = sourceRow[columnIndex];
			}
			componentSubset[rowIndex] = copiedRow;
		}
		return componentSubset;
	}
}