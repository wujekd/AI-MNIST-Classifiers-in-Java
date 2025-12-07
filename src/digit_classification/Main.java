package digit_classification;
import java.util.ArrayList;
import digit_classification.data.DataLoader;
import digit_classification.data.Dataset;
import digit_classification.data.DatasetUtils;
import digit_classification.experiments.ModelFactory;
import digit_classification.experiments.ParameterSet;
import digit_classification.models.KNN;
import digit_classification.models.MLP;
import digit_classification.models.RandomForest;
import digit_classification.models.SVM;
import digit_classification.preprocessing.SlidingWindowAugmenter;

public class Main {
	
	private static final boolean RUN_BASELINE_KNN = false;
	private static final boolean RUN_KNN_QUICK = false;
	private static final boolean RUN_SW_KNN = false;
	private static final boolean RUN_LITE_MLP_SWEEP = true;
	private static final boolean RUN_HEAVY_MLP_SWEEP = false;
	private static final boolean RUN_RANDOM_FOREST = false;
	private static final boolean RUN_SVM = false;
	private static final boolean RUN_LITE_SVM_SWEEP = false;
	private static final boolean RUN_HEAVY_SVM_SWEEP = false;

	public static void main(String[] args) {
//		System.out.println("Working directory = " + System.getProperty("user.dir"));
		DataLoader dataLoader = new DataLoader();
		Dataset trainingDataset = dataLoader.getTrainingDataset();
		Dataset testDataset = dataLoader.getTestDataset();
		
		if (RUN_BASELINE_KNN) runBaselineKnnSweep(dataLoader);
		if (RUN_SW_KNN) runSlidingWindowKnnSweep(dataLoader);
		if (RUN_KNN_QUICK) runKnnQuickTest(dataLoader);
		if (RUN_LITE_MLP_SWEEP) runLightweightMlpSweep(dataLoader);
		if (RUN_HEAVY_MLP_SWEEP) runHeavyMlpSweep(dataLoader);
		if (RUN_LITE_SVM_SWEEP) runLightweightSvmSweep(dataLoader);
		if (RUN_HEAVY_SVM_SWEEP) runHeavySvmSweep(dataLoader);
		if (RUN_RANDOM_FOREST) {
			RandomForest randomForest = new RandomForest();
			long[] duration = new long[1];
			double rfAccuracy = Evaluator.accuracyTest(randomForest, trainingDataset, testDataset, duration);
			System.out.printf("RandomForest accuracy: %.4f (time %.2fs)%n", rfAccuracy, duration[0] / 1_000_000_000.0);
			System.out.println("RandomForest accuracy: " + rfAccuracy);
		}
		if (RUN_SVM) {
			SVM svm = new SVM();
			long[] duration = new long[1];
			double svmAccuracy = Evaluator.accuracyTest(svm, trainingDataset, testDataset, duration);
			System.out.printf("SVM accuracy: %.4f (time %.2fs)%n", svmAccuracy, duration[0] / 1_000_000_000.0);
			System.out.println("SVM accuracy: " + svmAccuracy);
		}
		System.out.println("- Completed --");
	}
	
	private static void runBaselineKnnSweep(DataLoader loader) {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		ModelFactory knnFactory = params -> new KNN((int) params.get("k"));
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet().put("k", 1));
		grid.add(new ParameterSet().put("k", 2));
		grid.add(new ParameterSet().put("k", 3));
		grid.add(new ParameterSet().put("k", 4));
		grid.add(new ParameterSet().put("k", 5));
		grid.add(new ParameterSet().put("k", 6));
		Evaluator.runSweep(combined, 5, "KNN", knnFactory, grid, "KNN_SWEEP.csv");
	}
	
	private static void runSlidingWindowKnnSweep(DataLoader loader) {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		SlidingWindowAugmenter augmenter = new SlidingWindowAugmenter(8, 1);
		Dataset augmented = augmenter.augment(combined);
		ModelFactory knnFactory = params -> new KNN((int) params.get("k"));
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet().put("k", 1));
//		grid.add(new ParameterSet().put("k", 2));
//		grid.add(new ParameterSet().put("k", 3));
//		grid.add(new ParameterSet().put("k", 4));
		Evaluator.runSweep(augmented, 2, "KNN_SW", knnFactory, grid, "KNN_SWEEP_SW.csv");
	}

	private static void runLightweightMlpSweep(DataLoader loader) {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		Dataset tiny = DatasetUtils.subset(combined, 200);
		ModelFactory mlpFactory = params -> new MLP(
				(int) params.get("layers"),
				(int) params.get("neurons"),
				(double) params.get("lr"),
				(int) params.get("batch"),
				(int) params.get("epochs"));
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet()
				.put("layers", 1)
				.put("neurons", 32)
				.put("lr", 1.0)
				.put("batch", 16)
				.put("epochs", 80));
		grid.add(new ParameterSet()
				.put("layers", 1)
				.put("neurons", 48)
				.put("lr", 0.8)
				.put("batch", 20)
				.put("epochs", 100));
		Evaluator.runSweep(tiny, 5, "MLP", mlpFactory, grid, "MLP_SWEEP.csv");
	}

	private static void runHeavyMlpSweep(DataLoader loader) {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		ModelFactory mlpFactory = params -> new MLP(
				(int) params.get("layers"),
				(int) params.get("neurons"),
				(double) params.get("lr"),
				(int) params.get("batch"),
				(int) params.get("epochs"));
			// Sequential plan v3: stick to 1 hidden layer and nudge a single hyperparameter at a time
			// around the current best configuration (1×368, batch 20, 360 epochs).
			ArrayList<ParameterSet> grid = new ArrayList<>();
			// Stage 3: epoch fine-tune with the preferred neuron count (368).
			grid.add(new ParameterSet()
					.put("layers", 1)
					.put("neurons", 368)
					.put("lr", 0.13)
					.put("batch", 3)
					.put("epochs", 300));
			grid.add(new ParameterSet()
					.put("layers", 1)
					.put("neurons", 368)
					.put("lr", 0.13)
					.put("batch", 5)
					.put("epochs", 300));
			grid.add(new ParameterSet()
					.put("layers", 1)
					.put("neurons", 368)
					.put("lr", 0.13)
					.put("batch", 8)
					.put("epochs", 300));
			grid.add(new ParameterSet()
					.put("layers", 1)
					.put("neurons", 368)
					.put("lr", 0.13)
					.put("batch", 10)
					.put("epochs", 300));
		Evaluator.runSweep(combined, 3, "MLP_HEAVY", mlpFactory, grid, "MLP_SWEEP_HEAVY.csv");
	}

	private static void runLightweightSvmSweep(DataLoader loader) {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		Dataset tiny = DatasetUtils.subset(combined, 200);
		ModelFactory svmFactory = params -> new SVM(
				(double) params.get("C"),
				(double) params.get("tol"),
				(int) params.get("maxPasses"),
				(int) params.get("maxSamples"),
				SVM.KernelType.RBF,
				(double) params.get("gamma"),
				42L);
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet()
				.put("C", 0.8)
				.put("tol", 5e-3)
				.put("maxPasses", 2)
				.put("maxSamples", 200)
				.put("gamma", 0.05));
		grid.add(new ParameterSet()
				.put("C", 1.0)
				.put("tol", 5e-3)
				.put("maxPasses", 3)
				.put("maxSamples", 200)
				.put("gamma", 0.06));
		Evaluator.runSweep(tiny, 2, "SVM", svmFactory, grid, "SVM_SWEEP.csv");
	}

	private static void runHeavySvmSweep(DataLoader loader) {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		ModelFactory svmFactory = params -> new SVM(
				(double) params.get("C"),
				(double) params.get("tol"),
				(int) params.get("maxPasses"),
				(int) params.get("maxSamples"),
				SVM.KernelType.RBF,
				(double) params.get("gamma"),
				42L);

		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet()
				.put("C", 1.9)
				.put("tol", 8e-4)
				.put("maxPasses", 18)
				.put("maxSamples", 3600)
				.put("gamma", 0.0495));
		grid.add(new ParameterSet()
				.put("C", 1.9)
				.put("tol", 6e-4)
				.put("maxPasses", 22)
				.put("maxSamples", 3600)
				.put("gamma", 0.0495));
		grid.add(new ParameterSet()
				.put("C", 1.9)
				.put("tol", 4e-4)
				.put("maxPasses", 26)
				.put("maxSamples", 3600)
				.put("gamma", 0.0495));
		grid.add(new ParameterSet()
				.put("C", 1.9)
				.put("tol", 2e-4)
				.put("maxPasses", 30)
				.put("maxSamples", 3600)
				.put("gamma", 0.0495));
		grid.add(new ParameterSet()
				.put("C", 2.0)
				.put("tol", 8e-4)
				.put("maxPasses", 18)
				.put("maxSamples", 3600)
				.put("gamma", 0.051));
		grid.add(new ParameterSet()
				.put("C", 2.0)
				.put("tol", 6e-4)
				.put("maxPasses", 22)
				.put("maxSamples", 3600)
				.put("gamma", 0.051));
		grid.add(new ParameterSet()
				.put("C", 2.0)
				.put("tol", 4e-4)
				.put("maxPasses", 26)
				.put("maxSamples", 3600)
				.put("gamma", 0.051));
		grid.add(new ParameterSet()
				.put("C", 2.0)
				.put("tol", 2e-4)
				.put("maxPasses", 30)
				.put("maxSamples", 3600)
				.put("gamma", 0.051));
		Evaluator.runSweep(combined, 5, "SVM_HEAVY", svmFactory, grid, "SVM_SWEEP_HEAVY.csv");
	}
	private static void runKnnQuickTest(DataLoader loader) {
		
		KNN knn = new KNN(3);
		long[] duration = new long[1];
		double accuracy = Evaluator.accuracyTest(knn, loader.getTestDataset(), loader.getTrainingDataset(), duration);
		System.out.printf("KNN_QUICK training-on-training accuracy: %.4f (time %.2fs)%n",
				accuracy, duration[0] / 1_000_000_000.0);
	}
}
