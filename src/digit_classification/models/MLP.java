package digit_classification.models;

import java.util.List;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

public class MLP implements Classifier {
	// Instance variables
    private double[][] X;           // Training features with bias
    private double[][] Y;           // Training labels (one-hot encoded)
    private double[][] X_val;       // Validation features with bias
    private double[][] Y_val;       // Validation labels (one-hot encoded)
    private int L;                  // Number of hidden layers
    private int N_l;               // Neurons per hidden layer
    private int n_samples;         // Number of training samples
    private int[] layer_sizes;     // Array storing size of each layer
    private List<double[][]> weights;  // List of weight matrices between layers
    // Lists to store metrics
    private List<Double> train_loss;
    private List<Double> train_acc;
    private List<Double> val_loss;
    private List<Double> val_acc;
    private List<Double> train_time;
    private List<Double> tot_time;
    private List<List<Double>> metrics;
    
    /**
     * Constructor for MLP (Multi-Layer Perceptron)
     * @param X Training features
     * @param Y Training labels
     * @param X_val Validation features
     * @param Y_val Validation labels
     * @param L Number of hidden layers (default 1)
     * @param N_l Neurons per hidden layer (default 128)
     */
	public MLP() {
		// Store parameters
        this.L = L;
        this.N_l = N_l;
        this.n_samples = X.length;
	}

	@Override
	public void fit(Dataset trainingSet) {
		// TODO Auto-generated method stub
		
	}

	@Override
	public int predictOne(double[] digitArray) {
		// TODO Auto-generated method stub
		return 0;
	}
	
	
    @SuppressWarnings("unused")
	private double[][] addBiasColumn(double[][] X) {
        // Create new array with one extra column
        double[][] withBias = new double[X.length][X[0].length + 1];
        
        // Copy original data and add bias term (1.0)
        for (int i = 0; i < X.length; i++) {
            // Copy original features
            for (int j = 0; j < X[0].length; j++) {
                withBias[i][j] = X[i][j];
            }
            // Add bias term (1.0) as last column
            withBias[i][X[0].length] = 1.0;
        }
        return withBias;
    }
    
    @SuppressWarnings("unused")
	private double[][] oneHotEncode(double[] labels) {
        // Create matrix with rows = number of samples, columns = number of classes (10 for digits 0-9)
        double[][] encoded = new double[labels.length][10];
        
        // For each label
        for (int i = 0; i < labels.length; i++) {
            // Set 1.0 at the position corresponding to the digit
            // e.g., for digit 4, position 4 gets 1.0, rest stay 0.0
            encoded[i][(int)labels[i]] = 1.0;
        }
        
        return encoded;
    }
    

    private double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }
    
    @SuppressWarnings("unused")
	private double[][] sigmoid(double[][] x) {
        double[][] result = new double[x.length][x[0].length];
        for (int i = 0; i < x.length; i++) {
            for (int j = 0; j < x[0].length; j++) {
                result[i][j] = sigmoid(x[i][j]);
            }
        }
        return result;
    }

    @SuppressWarnings("unused")
	private double[][] softmax(double[][] x) {
        double[][] result = new double[x.length][x[0].length];
        
        for (int i = 0; i < x.length; i++) {
            // Find max for numerical stability
            double max = x[i][0];
            for (int j = 1; j < x[i].length; j++) {
                if (x[i][j] > max) max = x[i][j];
            }
            
            // Compute exp(x - max) and sum
            double sum = 0.0;
            for (int j = 0; j < x[i].length; j++) {
                result[i][j] = Math.exp(x[i][j] - max);
                sum += result[i][j];
            }
            
            // Normalize
            for (int j = 0; j < x[i].length; j++) {
                result[i][j] /= sum;
            }
        }
        return result;
    }

    @SuppressWarnings("unused")
	private double loss(double[][] y_pred, double[][] y) {
        double sum = 0.0;
        for (int i = 0; i < y.length; i++) {
            for (int j = 0; j < y[0].length; j++) {
                // Cross-entropy loss: -y * log(y_pred)
                if (y[i][j] > 0) {  // Avoid log(0) for zero entries
                    sum += -y[i][j] * Math.log(y_pred[i][j]);
                }
            }
        }
        return sum / y.length;  // Average loss per sample
    }

    @SuppressWarnings("unused")
	private double accuracy(double[][] y_pred, double[][] y) {
        int correct = 0;
        for (int i = 0; i < y.length; i++) {
            boolean allMatch = true;
            for (int j = 0; j < y[0].length; j++) {
                if (y_pred[i][j] != y[i][j]) {
                    allMatch = false;
                    break;
                }
            }
            if (allMatch) correct++;
        }
        return (double) correct / y.length;
    }
    
    @SuppressWarnings("unused")
	private double sigmoidPrime(double x) {
        double sx = sigmoid(x);
        return sx * (1.0 - sx);
    }
    
    @SuppressWarnings("unused")
	private double[][] sigmoidPrime(double[][] h) {
        double[][] result = new double[h.length][h[0].length];
        for (int i = 0; i < h.length; i++) {
            for (int j = 0; j < h[0].length; j++) {
                result[i][j] = h[i][j] * (1.0 - h[i][j]);
            }
        }
        return result;
    }
    
}
