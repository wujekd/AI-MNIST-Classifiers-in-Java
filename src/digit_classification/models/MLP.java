package digit_classification.models;

import java.util.ArrayList;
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
    private double lr;
    private List<double[][]> weights;  // List of weight matrices between layers
    private double[][] out;           // Network output
    private double[][][] h;          // Activations for each layer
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
    public MLP(int L, int N_l) {
        // Store network architecture parameters
        this.L = L;
        this.N_l = N_l;
        
        // Initialize metric lists
        train_loss = new ArrayList<>();
        train_acc = new ArrayList<>();
        val_loss = new ArrayList<>();
        val_acc = new ArrayList<>();
        train_time = new ArrayList<>();
        tot_time = new ArrayList<>();
        
        // Group metrics
        metrics = new ArrayList<>();
        metrics.add(train_loss);
        metrics.add(train_acc);
        metrics.add(val_loss);
        metrics.add(val_acc);
        metrics.add(train_time);
        metrics.add(tot_time);

        // Initialize metric lists
        train_loss = new ArrayList<>();
        train_acc = new ArrayList<>();
        val_loss = new ArrayList<>();
        val_acc = new ArrayList<>();
        train_time = new ArrayList<>();
        tot_time = new ArrayList<>();
        
        // Group metrics
        metrics = new ArrayList<>();
        metrics.add(train_loss);
        metrics.add(train_acc);
        metrics.add(val_loss);
        metrics.add(val_acc);
        metrics.add(train_time);
        metrics.add(tot_time);
    }

    @Override
    public void fit(Dataset trainingSet) {
        // Set default hyperparameters if not already set
        this.lr = 2;
        int batch_size = 8;
        int epochs = 250;
        
        // Get features from dataset
        double[][] X = trainingSet.data;
        
        // Initialize network if not already done
        if (this.weights == null) {
            this.n_samples = X.length;
            this.X = addBiasColumn(X);
            this.Y = oneHotEncode(trainingSet.labels);
            
            // Initialize layer sizes
            this.layer_sizes = new int[L + 2];  // input + L hidden + output
            layer_sizes[0] = this.X[0].length;  // input size (features + bias)
            for (int i = 1; i <= L; i++) {
                layer_sizes[i] = N_l;           // hidden layers
            }
            layer_sizes[L + 1] = 10;            // output layer (10 digits)
            

//            h = new double[L + 2][][];  // Create array of layers
//            for (int i = 0; i < L + 2; i++) {
//                // For input layer, include bias dimension
//                int layerWidth = (i == 0) ? layer_sizes[i] : layer_sizes[i] - 1;
//                h[i] = new double[n_samples][layer_sizes[i]];
//            }
            
            h = new double[L + 2][][];
            
            
            // Initialize weights
            initWeights();
        }
        
        for (int epoch = 0; epoch < epochs; epoch++) {
            long start = System.currentTimeMillis();
            
            // Initialize metrics for this epoch
            double train_loss = 0;
            double train_acc = 0;
            
            // Create batches
            int n_batches = n_samples / batch_size;
            for (int b = 0; b < n_batches; b++) {
                // Get batch data
                double[][] batch_x = new double[batch_size][X[0].length];
                double[][] batch_y = new double[batch_size][10];
                for (int i = 0; i < batch_size; i++) {
                    int idx = b * batch_size + i;
                    System.arraycopy(this.X[idx], 0, batch_x[i], 0, X[0].length);
                    System.arraycopy(this.Y[idx], 0, batch_y[i], 0, 10);
                }
             // Initialize layers for this batch size
                initLayers(batch_size);
                
                // Forward pass
                feedForward(batch_x);
                
                // Calculate metrics
                train_loss += loss(h[L+1], batch_y);
                train_acc += accuracy(toCategorical(h[L+1]), batch_y);
                
                // Backward pass
                backProp(batch_y);
            }
            
            // Average metrics
            train_loss /= n_batches;
            train_acc /= n_batches;
            
            // Store metrics
            this.train_loss.add(train_loss);
            this.train_acc.add(train_acc);
            
            // Calculate training time
            double train_time = (System.currentTimeMillis() - start) / 1000.0;
            this.train_time.add(train_time);
            
            // Print progress
            System.out.printf("Epoch %d: loss = %.3f | acc = %.3f | train_time = %.3f%n",
                            epoch + 1, train_loss, train_acc, train_time);
        }
    }
    
    @Override
    public int[] predictAll(double[][] data) {
        // Add bias term to input
        double[][] X = addBiasColumn(data);
        
        // Initialize results array
        int[] predictions = new int[data.length];
        
        // Process in batches to match network structure
        int batch_size = 32;  // Can be different from training batch size
        int n_batches = (int) Math.ceil(data.length / (double)batch_size);
        
        for (int b = 0; b < n_batches; b++) {
            // Calculate actual batch size (last batch might be smaller)
            int current_batch_size = Math.min(batch_size, data.length - b * batch_size);
            
            // Prepare batch
            double[][] batch_x = new double[current_batch_size][X[0].length];
            for (int i = 0; i < current_batch_size; i++) {
                int idx = b * batch_size + i;
                System.arraycopy(X[idx], 0, batch_x[i], 0, X[0].length);
            }
            
            initLayers(current_batch_size);
            // Forward pass
            feedForward(batch_x);
            
            // Get predictions for this batch
            double[][] batch_output = h[L+1];  // Output layer activations
            for (int i = 0; i < current_batch_size; i++) {
                int idx = b * batch_size + i;
                // Find index of maximum probability
                int maxIndex = 0;
                double maxValue = batch_output[i][0];
                for (int j = 1; j < batch_output[i].length; j++) {
                    if (batch_output[i][j] > maxValue) {
                        maxValue = batch_output[i][j];
                        maxIndex = j;
                    }
                }
                predictions[idx] = maxIndex;
            }
        }
        return predictions;
    }

    @Override
    public int predictOne(double[] sample) {
        // Create a batch of size 1
        double[][] batch = new double[1][];
        batch[0] = sample;
        
        // Use predictAll and return first result
        return predictAll(batch)[0];
    }
    
    private void initLayers(int batch_size) {
        for (int i = 0; i < L + 2; i++) {
            h[i] = new double[batch_size][layer_sizes[i]];
        }
    }
	
    private void initWeights() {
        weights = new ArrayList<>();
        
        // Initialize weights for each layer using Xavier/Glorot initialization
        for (int i = 0; i < layer_sizes.length - 1; i++) {
            int currentLayerSize = layer_sizes[i];
            int nextLayerSize = layer_sizes[i + 1];
            
            // Xavier initialization range: [-sqrt(6)/sqrt(fan_in + fan_out)]
            double limit = Math.sqrt(6.0 / (currentLayerSize + nextLayerSize));
            
            // Create weight matrix: [current_layer_size][next_layer_size]
            double[][] layerWeights = new double[currentLayerSize][nextLayerSize];
            for (int j = 0; j < currentLayerSize; j++) {
                for (int k = 0; k < nextLayerSize; k++) {
                    layerWeights[j][k] = (Math.random() * 2 * limit) - limit;
                }
            }
            weights.add(layerWeights);
            System.out.println("Initialized weights " + i + ": " + currentLayerSize + " x " + nextLayerSize);
        }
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
	private double[][] oneHotEncode(int[] labels) {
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
    
 // Converts network output probabilities to one-hot encoded format
    // Each row is an output for a single same
    @SuppressWarnings("unused")
	private double[][] toCategorical(double[][] x) {
        double[][] categorical = new double[x.length][x[0].length];
        for (int i = 0; i < x.length; i++) {
            // Find the index of maximum probability
            int maxIndex = 0;
            double maxValue = x[i][0];
            for (int j = 1; j < x[i].length; j++) {
                if (x[i][j] > maxValue) {
                    maxValue = x[i][j];
                    maxIndex = j;
                }
            }
            // Set 1.0 at max probability position
            categorical[i][maxIndex] = 1.0;
        }
        return categorical;
    }

    // Forward pass through the network
    @SuppressWarnings("unused")
	private void feedForward(double[][] batch) {
        // Store input as first layer activation
        h[0] = batch;
        
        // Process through hidden layers
        double[][] current = batch;
        for (int i = 0; i < weights.size(); i++) {
            // Matrix multiplication: current × weights[i]
            double[][] result = new double[current.length][weights.get(i)[0].length];
            for (int r = 0; r < current.length; r++) {
                for (int c = 0; c < weights.get(i)[0].length; c++) {
                    double sum = 0.0;
                    for (int k = 0; k < current[0].length; k++) {
                        sum += current[r][k] * weights.get(i)[k][c];
                    }
                    result[r][c] = sum;
                }
            }
            
            // Apply activation function
            if (i < weights.size() - 1) {
                // Hidden layers use sigmoid
                current = sigmoid(result);
            } else {
                // Output layer uses softmax
                current = softmax(result);
            }
            h[i + 1] = current;
        }
        
        // Store final output
        out = h[h.length - 1];
    }
    
    private void backProp(double[][] batch_y) {
        // Start with output layer error (output - target)
        double[][] delta = new double[batch_y.length][batch_y[0].length];
        for (int i = 0; i < batch_y.length; i++) {
            for (int j = 0; j < batch_y[0].length; j++) {
            	delta[i][j] = (h[L+1][i][j] - batch_y[i][j]) * sigmoidPrime(h[L+1][i][j]);
            }
        }
        
        // Propagate error backwards through the network
        for (int layer = L; layer >= 0; layer--) {
            // Get weight matrix for this layer
            double[][] w = weights.get(layer);
            int wRows = w.length;
            int wCols = w[0].length;
            
            // Calculate weight gradients
            double[][] weightGradients = new double[wRows][wCols];
            for (int i = 0; i < wRows; i++) {
                for (int j = 0; j < wCols; j++) {
                    double grad = 0.0;
                    for (int b = 0; b < batch_y.length; b++) {
                    	// Check bounds before accessing both h and delta
                        if (i < h[layer][b].length && j < delta[b].length) {
                            grad += h[layer][b][i] * delta[b][j];
                        }
                    }
                    weightGradients[i][j] = grad / batch_y.length;
                }
            }
            
            // Update weights
            for (int i = 0; i < wRows; i++) {
                for (int j = 0; j < wCols; j++) {
                    w[i][j] -= lr * weightGradients[i][j];
                }
            }
            
            // Propagate error to previous layer (if not at input)
            if (layer > 0) {
                int prevSize = h[layer-1][0].length;
                double[][] newDelta = new double[batch_y.length][prevSize];
                
                for (int b = 0; b < batch_y.length; b++) {
                    for (int i = 0; i < prevSize; i++) {
                        double sum = 0.0;
                        for (int j = 0; j < delta[0].length; j++) {
                            // Only use weights for non-bias inputs
                            if (i < w.length) {
                                sum += w[i][j] * delta[b][j];
                            }
                        }
                        newDelta[b][i] = sum * sigmoidPrime(h[layer-1][b][i]);
                    }
                }
                delta = newDelta;
            }
        }
    }
}