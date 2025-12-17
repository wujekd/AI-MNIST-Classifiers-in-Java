package digit_classification;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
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
import digit_classification.preprocessing.PcaProjector;
import digit_classification.preprocessing.SlidingWindowAugmenter;

/*
 *		▄▖    ▗   ▄▖  ▘▗   
 *		▐ █▌▛▘▜▘  ▚ ▌▌▌▜▘█▌
 *		▐ ▙▖▄▌▐▖  ▄▌▙▌▌▐▖▙▖
 * 
 *	Each test follows the structure:
 *
 *	1) Header Message: a message added to the csv before test restults
 *	2) logFile path: a csv in which the 
 *	3) Load 2 original datasets or merge if k-fold will be used
 *	4) Create a ModelFactory for the selected Classifier
 *	5) Execute all ParameterSets with a 'runSweep' or 'runOriginalSplit2-fold' Evaluator methods
 *
 *	Evaluator logs the results in both the console and the indicated .csv file.
 *	PrimeLogFile manages finding the destination .csv file vs file creation if not found (in header message and evaluator logs)
 */
class TestSuite {

	// Dependencies
	private final DataLoader loader;      // DataLoader instance for fetching datasets
	private final int quickSweepFolds;    // Number of folds for quick sweep tests

	TestSuite(DataLoader loader, int quickSweepFolds) {
		this.loader = loader;
		this.quickSweepFolds = quickSweepFolds;
	}

	/**
	 * Tests KNN with sliding-window augmentation and PCA on the original 2-fold split.
	 */
	void runKnnOriginalSplitTest() {
		final String logFile = "KNN_ORIGINAL_SPLIT.csv";
		primeLogFile(
				logFile,
				"Strict 2-fold evaluation that preserves the original dataset boundary (dataset1 vs dataset2).",
				"Fold 1 trains on dataset1/tests on dataset2; fold 2 swaps the roles.");
		Dataset firstSplit = loader.getTrainingDataset();
		Dataset secondSplit = loader.getTestDataset();
		ModelFactory knnFactory = params -> new KNN((int) params.get("k"));

		// SW+PCA variant to match the best-performing configuration found.
		ArrayList<ParameterSet> swPcaGrid = new ArrayList<>();
		swPcaGrid.add(new ParameterSet().put("k", 1).put("components", 53).put("train_aug", true));
		Evaluator.runOriginalSplitTwoFold(
				firstSplit,
				secondSplit,
				"KNN_ORIGINAL_SPLIT_SW_PCA",
				knnFactory,
				swPcaGrid,
				logFile,
				(train, test, params) -> {  // Data preprocessing. 
					SlidingWindowAugmenter augmenter = new SlidingWindowAugmenter(8, 1);
					Dataset augmentedTrain = augmenter.augment(train);
					PcaProjector projector = new PcaProjector((int) params.get("components"));
					projector.fit(augmentedTrain);
					Dataset projectedTrain = projector.transform(augmentedTrain);
					Dataset projectedTest = projector.transform(test);
					return new Evaluator.DatasetPair(projectedTrain, projectedTest);
				});
	}

	/**
	 * Fast k-fold sweep on KNN to verify basic functionality.
	 */
	void runKnnQuickSweep() {
		final String logFile = "KNN_QUICK_SWEEP.csv";
		primeLogFile(
				logFile,
				"Fast sanity sweep on the merged dataset using a configurable fold count.",
				"Designed to catch regressions quickly without running the heavy suite.");
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		ModelFactory knnFactory = params -> new KNN((int) params.get("k"));
		
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet().put("k", 1));
		grid.add(new ParameterSet().put("k", 3));
		Evaluator.runSweep(combined, quickSweepFolds, "KNN_QUICK", knnFactory, grid, logFile);
	}

	/**
	 * Comprehensive KNN test suite with PCA and sliding-window variants.
	 */
	void runKnnTestSuite() {
		final String logFile = "KNN_TESTSUITE.csv";
		primeLogFile(
				logFile,
				"Unified KNN evaluation using the original dataset boundary (dataset1 vs dataset2).",
				"Every scenario below uses the same 2-fold protocol so accuracy/time metrics are directly comparable.");
		Dataset firstSplit = loader.getTrainingDataset();
		Dataset secondSplit = loader.getTestDataset();
		ModelFactory knnFactory = params -> new KNN((int) params.get("k"));

		ArrayList<ParameterSet> pcaGrid = new ArrayList<>();
		pcaGrid.add(new ParameterSet().put("k", 1).put("components", 32));
		pcaGrid.add(new ParameterSet().put("k", 3).put("components", 32));
		pcaGrid.add(new ParameterSet().put("k", 1).put("components", 40));
		pcaGrid.add(new ParameterSet().put("k", 3).put("components", 40));
		Evaluator.runOriginalSplitTwoFold(
				firstSplit,
				secondSplit,
				"KNN_TESTSUITE_PCA",
				knnFactory,
				pcaGrid,
				logFile,
				(train, test, params) -> {
					PcaProjector projector = new PcaProjector((int) params.get("components"));
					projector.fit(train);
					Dataset projectedTrain = projector.transform(train);
					Dataset projectedTest = projector.transform(test);
					return new Evaluator.DatasetPair(projectedTrain, projectedTest);
				});

		ArrayList<ParameterSet> swPcaGrid = new ArrayList<>();
		swPcaGrid.add(new ParameterSet().put("k", 1).put("components", 48).put("train_aug", true));
		swPcaGrid.add(new ParameterSet().put("k", 3).put("components", 48).put("train_aug", true));
		swPcaGrid.add(new ParameterSet().put("k", 1).put("components", 64).put("train_aug", true));
		swPcaGrid.add(new ParameterSet().put("k", 3).put("components", 64).put("train_aug", true));
		Evaluator.runOriginalSplitTwoFold(
				firstSplit,
				secondSplit,
				"KNN_TESTSUITE_SW_PCA",
				knnFactory,
				swPcaGrid,
				logFile,
				(train, test, params) -> {
					SlidingWindowAugmenter augmenter = new SlidingWindowAugmenter(8, 1);
					Dataset augmentedTrain = augmenter.augment(train);
					PcaProjector projector = new PcaProjector((int) params.get("components"));
					projector.fit(augmentedTrain);
					Dataset projectedTrain = projector.transform(augmentedTrain);
					Dataset projectedTest = projector.transform(test);
					return new Evaluator.DatasetPair(projectedTrain, projectedTest);
				});
	}

	/**
	 * Tests MLP on the original 2-fold split with tuned hyperparameters.
	 */
	void runMlpOriginalSplitTest() {
		final String logFile = "MLP_ORIGINAL_SPLIT.csv";
		primeLogFile(
				logFile,
				"MLP evaluated as dataset1 vs dataset2.",
				"Two folds: train on dataset1/test on dataset2, then swap.");
		Dataset firstSplit = loader.getTrainingDataset();
		Dataset secondSplit = loader.getTestDataset();
		ModelFactory mlpFactory = params -> new MLP(
				(int) params.get("layers"),
				(int) params.get("neurons"),
				(double) params.get("lr"),
				(int) params.get("batch"),
				(int) params.get("epochs"));
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet()
				.put("layers", 1)
				.put("neurons", 368)
				.put("lr", 0.55)
				.put("batch", 20)
				.put("epochs", 360));
		grid.add(new ParameterSet()
				.put("layers", 1)
				.put("neurons", 352)
				.put("lr", 0.60)
				.put("batch", 20)
				.put("epochs", 320));
		Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "MLP_ORIGINAL_SPLIT", mlpFactory, grid, logFile);
	}

	/**
	 * Tests SVM with RBF kernel on the original 2-fold split.
	 */
	void runSvmOriginalSplitTest() {
		final String logFile = "SVM_ORIGINAL_SPLIT.csv";
		primeLogFile(
				logFile,
				"SVM evaluated with the canonical dataset boundary (dataset1 vs dataset2).",
				"Two folds: train on dataset1/test on dataset2, then swap.");
		Dataset firstSplit = loader.getTrainingDataset();
		Dataset secondSplit = loader.getTestDataset();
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
				.put("profile", "precision_c2_g050")
				.put("C", 2.0)
				.put("tol", 4e-4)
				.put("maxPasses", 22)
				.put("maxSamples", 5000)
				.put("gamma", 0.05));
		grid.add(new ParameterSet()
				.put("profile", "flagship_c2_g051")
				.put("C", 2.0)
				.put("tol", 3e-4)
				.put("maxPasses", 36)
				.put("maxSamples", 4800)
				.put("gamma", 0.051));
		Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "SVM_ORIGINAL_SPLIT", svmFactory, grid, logFile);
	}

	/**
	 * Tests RandomForest on the original 2-fold split with varying tree counts.
	 */
	void runRandomForestOriginalSplitTest() {
		final String logFile = "RF_ORIGINAL_SPLIT.csv";
		primeLogFile(
				logFile,
				"RandomForest evaluated with the canonical dataset boundary (dataset1 vs dataset2).",
				"Two folds: train on dataset1/test on dataset2, then swap.");
		Dataset firstSplit = loader.getTrainingDataset();
		Dataset secondSplit = loader.getTestDataset();
		ModelFactory rfFactory = params -> new RandomForest(
				(int) params.get("trees"),
				(int) params.get("depth"),
				(int) params.get("min_split"),
				(double) params.get("feature_ratio"),
				((Number) params.get("seed")).longValue());
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet()
				.put("profile", "baseline_balanced")
				.put("trees", 75)
				.put("depth", 16)
				.put("min_split", 4)
				.put("feature_ratio", 0.35)
				.put("seed", 42L));
		grid.add(new ParameterSet()
				.put("profile", "fast_shallow")
				.put("trees", 40)
				.put("depth", 12)
				.put("min_split", 3)
				.put("feature_ratio", 0.25)
				.put("seed", 1337L));
		Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "RF_ORIGINAL_SPLIT", rfFactory, grid, logFile);
	}

	/**
	 * Quick MLP sweep on a small subset for fast iteration during development.
	 */
	void runLightweightMlpSweep() {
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

	/**
	 * Full MLP sweep on the complete dataset with heavier hyperparameter configurations.
	 */
	void runHeavyMlpSweep() {
		Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
		ModelFactory mlpFactory = params -> new MLP(
				(int) params.get("layers"),
				(int) params.get("neurons"),
				(double) params.get("lr"),
				(int) params.get("batch"),
				(int) params.get("epochs"));
		// around the current best configuration (1×368, batch 20, 360 epochs).
		ArrayList<ParameterSet> grid = new ArrayList<>();
		grid.add(new ParameterSet().put("layers", 1).put("neurons", 420).put("lr", 0.09).put("batch", 20).put("epochs", 450));
		grid.add(new ParameterSet().put("layers", 2).put("neurons", 256).put("lr", 0.08).put("batch", 18).put("epochs", 400));
		Evaluator.runSweep(combined, 3, "MLP_HEAVY", mlpFactory, grid, "MLP_SWEEP_HEAVY.csv");
	}
	
	/**
	 * Quick SVM sweep on a small subset for SMO calibration.
	 */
	void runLightweightSvmSweep() {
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
	/**
	 * Full SVM sweep on the complete dataset with aggressive hyperparameters.
	 */
	void runHeavySvmSweep() {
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
		grid.add(new ParameterSet().put("C", 2.2).put("tol", 2e-4).put("maxPasses", 85).put("maxSamples", 6500).put("gamma", 0.0545));
		grid.add(new ParameterSet().put("C", 2.2).put("tol", 1.5e-4).put("maxPasses", 90).put("maxSamples", 6500).put("gamma", 0.056));
		Evaluator.runSweep(combined, 5, "SVM_HEAVY", svmFactory, grid, "SVM_SWEEP_HEAVY.csv");
	}
	/**
	 * Quick sanity check that trains on test data to verify KNN memorization behavior.
	 */
	void runKnnQuickTest() {
		KNN knn = new KNN(3);
		long[] duration = new long[1];
		double accuracy = Evaluator.accuracyTest(knn, loader.getTestDataset(), loader.getTrainingDataset(), duration);
		System.out.printf("KNN_QUICK training-on-training accuracy: %.4f (time %.2fs)%n",
				accuracy, duration[0] / 1_000_000_000.0);
	}

	/**
	 * Ensures every sweep writes into a CSV that starts with human-readable context followed by the
	 * canonical header row. Idempotent: if the file already exists (continuing a prior run), this
	 * method does nothing so new rows simply append.
	 */
	private void primeLogFile(String fileName, String... comments) {
		Path path = Path.of(fileName);
		if (Files.exists(path)) {
			return;
		}
		StringBuilder builder = new StringBuilder();
		for (String comment : comments) {
			builder.append("# ").append(comment).append(System.lineSeparator());
		}
		builder.append("date,model,fold,params,accuracy,duration_seconds").append(System.lineSeparator());
		try {
			Files.writeString(path, builder.toString());
		} catch (IOException e) {
			throw new RuntimeException("Failed to prime log file " + fileName, e);
		}
	}
}
