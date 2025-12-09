package digit_classification.preprocessing;

import java.util.Arrays;

import digit_classification.data.Dataset;

/**
 * Simple PCA preprocessor that learns a projection from a supplied {@link Dataset} and can then
 * project any compatible dataset down to the requested dimensionality. Mirrors the ergonomics of
 * {@link SlidingWindowAugmenter} so callers can compose preprocessing steps prior to invoking
 * {@code Evaluator.runSweep}.
 */
public final class PcaProjector {

	private final int targetDimensions;
	private final boolean whiten;
	private double[] meanVector;
	private double[][] components;
	private double[] eigenValues;
	private int originalDimension;
	private boolean fitted;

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
		int samples = data.length;
		int dimension = data[0].length;
		if (samples < 2) {
			throw new IllegalArgumentException("PCA requires at least two samples.");
		}
		originalDimension = dimension;
		meanVector = new double[dimension];
		for (int i = 0; i < samples; i++) {
			double[] row = data[i];
			if (row == null || row.length != dimension) {
				throw new IllegalArgumentException("All samples must share the same dimensionality.");
			}
			for (int j = 0; j < dimension; j++) {
				meanVector[j] += row[j];
			}
		}
		double invSampleCount = 1.0 / samples;
		for (int j = 0; j < dimension; j++) {
			meanVector[j] *= invSampleCount;
		}

		double[][] covariance = computeCovariance(data, meanVector);
		computeComponents(covariance);
		fitted = true;
	}

	private double[][] computeCovariance(double[][] data, double[] mean) {
		int samples = data.length;
		int dimension = mean.length;
		double[][] cov = new double[dimension][dimension];
		for (int s = 0; s < samples; s++) {
			double[] centered = new double[dimension];
			for (int j = 0; j < dimension; j++) {
				centered[j] = data[s][j] - mean[j];
			}
			for (int i = 0; i < dimension; i++) {
				double ci = centered[i];
				for (int j = i; j < dimension; j++) {
					cov[i][j] += ci * centered[j];
				}
			}
		}
		double scale = 1.0 / (samples - 1);
		for (int i = 0; i < dimension; i++) {
			for (int j = i; j < dimension; j++) {
				cov[i][j] *= scale;
				if (i != j) {
					cov[j][i] = cov[i][j];
				}
			}
		}
		return cov;
	}

	private void computeComponents(double[][] covariance) {
		int dimension = covariance.length;
		int compsToCompute = Math.min(targetDimensions, dimension);
		double[][] working = copyMatrix(covariance);
		double[][] derivedComponents = new double[compsToCompute][dimension];
		double[] derivedEigenValues = new double[compsToCompute];
		int actualComponents = 0;
		// Deterministic seeding lets sweeps remain reproducible.
		double[] seed = new double[dimension];
		Arrays.fill(seed, 1.0 / Math.sqrt(dimension));
		for (int comp = 0; comp < compsToCompute; comp++) {
			double[] eigenVector = powerIteration(working, seed, 1000, 1e-9);
			double eigenValue = dot(eigenVector, multiply(working, eigenVector));
			if (Math.abs(eigenValue) < 1e-12) {
				break;
			}
			derivedComponents[actualComponents++] = eigenVector;
			derivedEigenValues[actualComponents - 1] = eigenValue;
			deflate(working, eigenVector, eigenValue);
		}
		components = Arrays.copyOf(derivedComponents, actualComponents);
		eigenValues = Arrays.copyOf(derivedEigenValues, actualComponents);
	}

	private double[] powerIteration(double[][] matrix, double[] initial, int maxIterations, double tolerance) {
		int dimension = initial.length;
		double[] vector = Arrays.copyOf(initial, dimension);
		normalize(vector);
		double[] next = new double[dimension];
		for (int iter = 0; iter < maxIterations; iter++) {
			next = multiply(matrix, vector);
			double norm = norm(next);
			if (norm == 0.0) {
				vector = Arrays.copyOf(next, dimension);
				break;
			}
			for (int i = 0; i < dimension; i++) {
				next[i] /= norm;
			}
			if (distance(vector, next) < tolerance) {
				vector = Arrays.copyOf(next, dimension);
				break;
			}
			vector = Arrays.copyOf(next, dimension);
		}
		return vector;
	}

	private void deflate(double[][] matrix, double[] eigenVector, double eigenValue) {
		int dimension = eigenVector.length;
		for (int i = 0; i < dimension; i++) {
			for (int j = i; j < dimension; j++) {
				double delta = eigenValue * eigenVector[i] * eigenVector[j];
				matrix[i][j] -= delta;
				if (i != j) {
					matrix[j][i] -= delta;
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
		int samples = data.length;
		int componentsCount = components.length;
		double[][] projected = new double[samples][componentsCount];
		for (int s = 0; s < samples; s++) {
			double[] row = data[s];
			for (int c = 0; c < componentsCount; c++) {
				double projection = 0.0;
				double[] basis = components[c];
				for (int j = 0; j < originalDimension; j++) {
					projection += basis[j] * (row[j] - meanVector[j]);
				}
				if (whiten) {
					double eigenValue = eigenValues != null && c < eigenValues.length ? eigenValues[c] : 0.0;
					if (eigenValue > 1e-12) {
						projection /= Math.sqrt(eigenValue);
					} else {
						projection = 0.0;
					}
				}
				projected[s][c] = projection;
			}
		}
		return projected;
	}

	private static double[] multiply(double[][] matrix, double[] vector) {
		int rows = matrix.length;
		double[] result = new double[rows];
		for (int i = 0; i < rows; i++) {
			double sum = 0.0;
			double[] row = matrix[i];
			for (int j = 0; j < row.length; j++) {
				sum += row[j] * vector[j];
			}
			result[i] = sum;
		}
		return result;
	}

	private static double dot(double[] a, double[] b) {
		double sum = 0.0;
		for (int i = 0; i < a.length; i++) {
			sum += a[i] * b[i];
		}
		return sum;
	}

	private static double norm(double[] vector) {
		return Math.sqrt(dot(vector, vector));
	}

	private static double distance(double[] a, double[] b) {
		double sum = 0.0;
		for (int i = 0; i < a.length; i++) {
			double diff = a[i] - b[i];
			sum += diff * diff;
		}
		return Math.sqrt(sum);
	}

	private static void normalize(double[] vector) {
		double norm = norm(vector);
		if (norm == 0.0) {
			return;
		}
		for (int i = 0; i < vector.length; i++) {
			vector[i] /= norm;
		}
	}

	private static double[][] copyMatrix(double[][] matrix) {
		double[][] copy = new double[matrix.length][matrix[0].length];
		for (int i = 0; i < matrix.length; i++) {
			copy[i] = Arrays.copyOf(matrix[i], matrix[i].length);
		}
		return copy;
	}
}
