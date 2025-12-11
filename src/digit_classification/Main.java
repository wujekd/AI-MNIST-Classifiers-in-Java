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

/* MAIN
 * 
 *					▖  ▖▖ ▖▄▖▄▖▄▖  ▄ ▄▖▄▖▄▖▄▖▄▖  ▄▖▄▖
 * 					▛▖▞▌▛▖▌▐ ▚ ▐   ▌▌▐ ▌ ▐ ▐ ▚   ▌▌▐
 * 					▌▝ ▌▌▝▌▟▖▄▌▐   ▙▘▟▖▙▌▟▖▐ ▄▌  ▛▌▟▖
 *
 *				▄▖▄▖▄▖▄▖▄▖▖ ▖▄▖▄▖▄▖▄▖▖ ▖  ▄▖▖▖▄▖▄▖▄▖▖  ▖
 *				▙▘▙▖▌ ▌▌▌ ▛▖▌▐ ▐ ▐ ▌▌▛▖▌  ▚ ▌▌▚ ▐ ▙▖▛▖▞▌
 *				▌▌▙▖▙▖▙▌▙▌▌▝▌▟▖▐ ▟▖▙▌▌▝▌  ▄▌▐ ▄▌▐ ▙▖▌▝ ▌
 *
 *
 *
 *	System Execution Structure
 *	------------------
 *	1. Data provisioning: DataLoader performs lazy CSV ingestion and yields
 *	   Dataset objects (`double[][] features`, `int[] labels`). DatasetUtils
 *	   merges train/test splits, subsets sampled views for small sweeps, and
 *	   wires optional SlidingWindowAugmenter outputs prior to evaluation.
 *	2. Experiment harness: every RUN_* boolean gates a deterministic workflow
 *	   that instantiates a ModelFactory lambda, enumerates ParameterSet grids,
 *	   and dispatches to Evaluator.runSweep for uniform k-fold orchestration.
 *	   Point-estimate scenarios defer to Evaluator.accuracyTest for timing.
 *	3. Model coverage: toggles span baseline KNN, sliding-window KNN, a fast
 *	   single-shot KNN validation, lightweight/heavy MLP grids, two SVM sweep
 *	   profiles, and RandomForest/SVM baselines for sanity verification.
 *	4. Telemetry + logging: sweeps emit CSV rows (`MLP_SWEEP.csv`, etc.) with
 *	   fold identifiers, hyperparameter tuples, accuracy, and elapsed time.
 *	   These rows are mirrored to stdout for at-a-glance monitoring and are
 *	   ingested by the Python notebooks for comparative visualizations.
 *
 *
 *
 *  File Structure:
 * 
 * 		1) The main function with TEST CONTROL flags and conditional triggers for those tests
 * 		2) The Algorithm classes:
 * 			- KNN (followed by the Sliding Window and the PCA preprocessors)
 * 			- Random Forest
 * 			- MLP
 * 			- SVM
 *		3) DataLoader and related classes
 *		4) Evaluator and testing related classes
 */

public class Main {
	/*
	 * 	▄▖▄▖▄▖▄▖  ▄▖▄▖▖ ▖▄▖▄▖▄▖▖   ▐▘▜        
	 *	▐ ▙▖▚ ▐   ▌ ▌▌▛▖▌▐ ▙▘▌▌▌   ▜▘▐ ▀▌▛▌▛▘▖
	 *	▐ ▙▖▄▌▐   ▙▖▙▌▌▝▌▐ ▌▌▙▌▙▖  ▐ ▐▖█▌▙▌▄▌▖
     *                                   ▄▌   
     *                            
	 *	There are 3 tests for each solution:
	 *
 	 *	1) ORIGINAL_SPLIT - 2-fold test on the original data split (skip data merge + k-fold logic)
 	 *	2) QUICK_SWEEP    - k-fold test with light settings. Where k is set with the QUICK_SWEEP_FOLDS variable in TEST CONTROL
 	 *	3) TESTSUITE      - extensive set of tests with heavy settings. 
 	 *
 	 *	The flags in 'TEST CONTROL' below allow to select tests that will be performed.
 	 *
	 */
	private static final int     QUICK_SWEEP_FOLDS =      3; // quick k setter for all QUICK_SWEEP tests
	
	// KNN tests
	private static final boolean RUN_KNN_ORIGINAL_SPLIT = false;
	private static final boolean RUN_KNN_QUICK_SWEEP =    false;
	private static final boolean RUN_KNN_TESTSUITE =      false;
	
	// MLP tests
	private static final boolean RUN_MLP_ORIGINAL_SPLIT = false;
	private static final boolean RUN_MLP_QUICK_SWEEP =    false;
	private static final boolean RUN_MLP_TESTSUITE =      false;
	
	// SVM tests
	private static final boolean RUN_SVM_ORIGINAL_SPLIT = true;
	private static final boolean RUN_SVM_QUICK_SWEEP =    false;
	private static final boolean RUN_SVM_TESTSUITE =      false;
	
	// RandomForest tests
	private static final boolean RUN_RF_ORIGINAL_SPLIT =  false;
	private static final boolean RUN_RF_QUICK_SWEEP =     false;
	private static final boolean RUN_RF_TESTSUITE =       false;

	public static void main(String[] args) {
		
		//		System.out.println("Working directory = " + System.getProperty("user.dir")); // useful for data load debugging
		TestSuite tests = new TestSuite(new DataLoader());

		// 				- TEST TRIGGERS -
		if (RUN_KNN_ORIGINAL_SPLIT) tests.runKnnOriginalSplitTest();
		if (RUN_KNN_QUICK_SWEEP)    tests.runKnnQuickSweep();
		if (RUN_KNN_TESTSUITE)      tests.runKnnTestSuite();
		
		if (RUN_MLP_ORIGINAL_SPLIT) tests.runMlpOriginalSplitTest();
		if (RUN_MLP_QUICK_SWEEP)    tests.runLightweightMlpSweep();
		if (RUN_MLP_TESTSUITE)      tests.runHeavyMlpSweep();
		
		if (RUN_SVM_ORIGINAL_SPLIT) tests.runSvmOriginalSplitTest();
		if (RUN_SVM_QUICK_SWEEP)    tests.runLightweightSvmSweep();
		if (RUN_SVM_TESTSUITE)      tests.runHeavySvmSweep();
		
		if (RUN_RF_ORIGINAL_SPLIT)  tests.runRandomForestOriginalSplitTest();
		if (RUN_RF_QUICK_SWEEP)     tests.runRandomForestQuickSweep();
		if (RUN_RF_TESTSUITE)       tests.runRandomForestTestSuite();
		
		System.out.println("- Completed --");
	}

	/* 	▄▖    ▗   ▄▖  ▘▗   
	 *	▐ █▌▛▘▜▘  ▚ ▌▌▌▜▘█▌
	 *	▐ ▙▖▄▌▐▖  ▄▌▙▌▌▐▖▙▖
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
	private static class TestSuite {
		private final DataLoader loader;

		private TestSuite(DataLoader loader) {
			this.loader = loader;
		}

		void runKnnOriginalSplitTest() {
			final String logFile = "KNN_ORIGINAL_SPLIT.csv";
			primeLogFile(
					logFile,
					"Strict 2-fold evaluation that preserves the original dataset boundary (dataset1 vs dataset2).",
					"Fold 1 trains on dataset1/tests on dataset2; fold 2 swaps the roles.");
			Dataset firstSplit = loader.getTrainingDataset();
			Dataset secondSplit = loader.getTestDataset();
			ModelFactory knnFactory = params -> new KNN((int) params.get("k"));
			
			// Pure KNN no preprocessing
			ArrayList<ParameterSet> grid = new ArrayList<>();
			grid.add(new ParameterSet().put("k", 1));
			grid.add(new ParameterSet().put("k", 3));
			Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "KNN_ORIGINAL_SPLIT", knnFactory, grid, logFile);

			// SW+PCA variant to match the best-performing configuration found.
			ArrayList<ParameterSet> swPcaGrid = new ArrayList<>();
			swPcaGrid.add(new ParameterSet().put("k", 1).put("components", 48).put("train_aug", true));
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
			Evaluator.runSweep(combined, QUICK_SWEEP_FOLDS, "KNN_QUICK", knnFactory, grid, logFile);
		}

		void runKnnTestSuite() {
			final String logFile = "KNN_TESTSUITE.csv";
			primeLogFile(
					logFile,
					"Unified KNN evaluation using the original dataset boundary (dataset1 vs dataset2).",
					"Every scenario below uses the same 2-fold protocol so accuracy/time metrics are directly comparable.");
			Dataset firstSplit = loader.getTrainingDataset();
			Dataset secondSplit = loader.getTestDataset();
			ModelFactory knnFactory = params -> new KNN((int) params.get("k"));

			ArrayList<ParameterSet> baselineGrid = new ArrayList<>();
			baselineGrid.add(new ParameterSet().put("k", 1));
			baselineGrid.add(new ParameterSet().put("k", 3));
			baselineGrid.add(new ParameterSet().put("k", 5));
			Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "KNN_TESTSUITE_BASELINE", knnFactory, baselineGrid, logFile);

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
			grid.add(new ParameterSet()
					.put("layers", 1)
					.put("neurons", 352)
					.put("lr", 0.60)
					.put("batch", 20)
					.put("epochs", 480));
			Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "MLP_ORIGINAL_SPLIT", mlpFactory, grid, logFile);
		}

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
			grid.add(new ParameterSet()
					.put("profile", "balanced_c1_95_g0485")
					.put("C", 1.95)
					.put("tol", 3e-4)
					.put("maxPasses", 26)
					.put("maxSamples", 4200)
					.put("gamma", 0.0485));
			grid.add(new ParameterSet()
					.put("profile", "fast_c1_8_g047")
					.put("C", 1.8)
					.put("tol", 5e-4)
					.put("maxPasses", 24)
					.put("maxSamples", 4200)
					.put("gamma", 0.047));
			grid.add(new ParameterSet()
					.put("profile", "high_margin_c2_15_g0525")
					.put("C", 2.15)
					.put("tol", 2e-4)
					.put("maxPasses", 40)
					.put("maxSamples", 5200)
					.put("gamma", 0.0525));
			grid.add(new ParameterSet()
					.put("profile", "extreme_c2_2_g056")
					.put("C", 2.2)
					.put("tol", 1.5e-4)
					.put("maxPasses", 90)
					.put("maxSamples", 7000)
					.put("gamma", 0.056));
			Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "SVM_ORIGINAL_SPLIT", svmFactory, grid, logFile);
		}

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
			grid.add(new ParameterSet()
					.put("profile", "high_capacity")
					.put("trees", 120)
					.put("depth", 18)
					.put("min_split", 2)
					.put("feature_ratio", 0.50)
					.put("seed", 9001L));
			grid.add(new ParameterSet()
					.put("profile", "burst_depth")
					.put("trees", 150)
					.put("depth", 22)
					.put("min_split", 2)
					.put("feature_ratio", 0.45)
					.put("seed", 7L));
			grid.add(new ParameterSet()
					.put("profile", "wide_votes")
					.put("trees", 220)
					.put("depth", 18)
					.put("min_split", 2)
					.put("feature_ratio", 0.60)
					.put("seed", 2025L));
			grid.add(new ParameterSet()
					.put("profile", "micro_ensemble")
					.put("trees", 30)
					.put("depth", 10)
					.put("min_split", 5)
					.put("feature_ratio", 0.20)
					.put("seed", 111L));
			grid.add(new ParameterSet()
					.put("profile", "aggressive_features")
					.put("trees", 90)
					.put("depth", 14)
					.put("min_split", 3)
					.put("feature_ratio", 0.55)
					.put("seed", 314L));
			grid.add(new ParameterSet()
					.put("profile", "ultra_shallow")
					.put("trees", 60)
					.put("depth", 8)
					.put("min_split", 6)
					.put("feature_ratio", 0.30)
					.put("seed", 2718L));
			Evaluator.runOriginalSplitTwoFold(firstSplit, secondSplit, "RF_ORIGINAL_SPLIT", rfFactory, grid, logFile);
		}

		void runRandomForestQuickSweep() {
			System.out.println("[Placeholder] RandomForest quick sweep not yet implemented.");
		}

		void runRandomForestTestSuite() {
			System.out.println("[Placeholder] RandomForest heavy testsuite not yet implemented.");
		}

		void runLightweightMlpSweep() {
			// Down-sample for fast iteration and probe a couple of small hyperparameter combos.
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

		void runHeavyMlpSweep() {
			// Full dataset, fixed architecture, sweeping mini-batch size to study convergence speed.
			Dataset combined = DatasetUtils.merge(loader.getTrainingDataset(), loader.getTestDataset());
			ModelFactory mlpFactory = params -> new MLP(
					(int) params.get("layers"),
					(int) params.get("neurons"),
					(double) params.get("lr"),
					(int) params.get("batch"),
					(int) params.get("epochs"));
			// Sequential plan v3: stick to 1 hidden layer and nudge a single param at a time
			// around the current best configuration (1×368, batch 20, 360 epochs).
			ArrayList<ParameterSet> grid = new ArrayList<>();
			grid.add(new ParameterSet().put("layers", 1).put("neurons", 368).put("lr", 0.13).put("batch", 3).put("epochs", 300));
			grid.add(new ParameterSet().put("layers", 1).put("neurons", 368).put("lr", 0.13).put("batch", 5).put("epochs", 320));
			grid.add(new ParameterSet().put("layers", 1).put("neurons", 368).put("lr", 0.12).put("batch", 8).put("epochs", 360));
			grid.add(new ParameterSet().put("layers", 1).put("neurons", 384).put("lr", 0.10).put("batch", 16).put("epochs", 420));
			grid.add(new ParameterSet().put("layers", 1).put("neurons", 420).put("lr", 0.09).put("batch", 20).put("epochs", 450));
			grid.add(new ParameterSet().put("layers", 2).put("neurons", 256).put("lr", 0.08).put("batch", 18).put("epochs", 400));
			grid.add(new ParameterSet().put("layers", 2).put("neurons", 288).put("lr", 0.07).put("batch", 24).put("epochs", 500));
			grid.add(new ParameterSet().put("layers", 3).put("neurons", 256).put("lr", 0.06).put("batch", 32).put("epochs", 550));
			Evaluator.runSweep(combined, 3, "MLP_HEAVY", mlpFactory, grid, "MLP_SWEEP_HEAVY.csv");
		}
		
		void runLightweightSvmSweep() {
			// Small-sample SMO calibration used before committing to the heavy sweep.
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
		void runHeavySvmSweep() {
			// Maximal sweep that mirrors the production configuration used in the report notebooks.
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
			grid.add(new ParameterSet().put("C", 1.8).put("tol", 8e-4).put("maxPasses", 40).put("maxSamples", 4000).put("gamma", 0.045));
			grid.add(new ParameterSet().put("C", 1.9).put("tol", 6e-4).put("maxPasses", 50).put("maxSamples", 4500).put("gamma", 0.048));
			grid.add(new ParameterSet().put("C", 1.9).put("tol", 4e-4).put("maxPasses", 60).put("maxSamples", 5000).put("gamma", 0.0495));
			grid.add(new ParameterSet().put("C", 1.9).put("tol", 2e-4).put("maxPasses", 70).put("maxSamples", 5000).put("gamma", 0.0505));
			grid.add(new ParameterSet().put("C", 2.0).put("tol", 3e-4).put("maxPasses", 70).put("maxSamples", 5500).put("gamma", 0.052));
			grid.add(new ParameterSet().put("C", 2.0).put("tol", 2e-4).put("maxPasses", 80).put("maxSamples", 6000).put("gamma", 0.053));
			grid.add(new ParameterSet().put("C", 2.2).put("tol", 2e-4).put("maxPasses", 85).put("maxSamples", 6500).put("gamma", 0.0545));
			grid.add(new ParameterSet().put("C", 2.2).put("tol", 1.5e-4).put("maxPasses", 90).put("maxSamples", 6500).put("gamma", 0.056));
			Evaluator.runSweep(combined, 5, "SVM_HEAVY", svmFactory, grid, "SVM_SWEEP_HEAVY.csv");
		}
		void runKnnQuickTest() {
			// Sanity check that flips the dataset order to stress-test memorization / overfit risk.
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
}
