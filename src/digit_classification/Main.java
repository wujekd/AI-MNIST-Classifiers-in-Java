package digit_classification;

import digit_classification.data.DataLoader;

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
 *	System Execution Structure
 *
 *	1. 	The DataLoader loads the datasets to program memory.
 *	2. 	Tests are executed based on TEST CONTROL flags.
 *	3. 	The Evaluator performs a 2-fold test on the original split or k-fold on merged data.
 *
 *
 *  File Structure:
 * 
 * 		1) Main function with TEST CONTROL flags and conditional triggers for those tests
 * 		2) Algorithm Classes:
 * 			- KNN (followed by the Sliding Window and the PCA preprocessors)
 * 			- Random Forest
 * 			- MLP
 * 			- SVM
 *		3) TestingSuite Class (test settings)
 *		4) DataLoader, Evaluator (test logic) and related classes
 */
public class Main {
	/*
	 * 	▄▖▄▖▄▖▄▖  ▄▖▄▖▖ ▖▄▖▄▖▄▖▖   ▐▘▜        
	 *	▐ ▙▖▚ ▐   ▌ ▌▌▛▖▌▐ ▙▘▌▌▌   ▜▘▐ ▀▌▛▌▛▘▖
	 *	▐ ▙▖▄▌▐   ▙▖▙▌▌▝▌▐ ▌▌▙▌▙▖  ▐ ▐▖█▌▙▌▄▌▖
     *                                   ▄▌   
     *                            
	 *	There are 3 tests for each solution (except the random forest):
	 *
 	 *	1) ORIGINAL_SPLIT - 2-fold test on the original data split (skip data merge + k-fold logic)
 	 *	2) QUICK_SWEEP    - k-fold test with light settings. Where k is set with the QUICK_SWEEP_FOLDS variable in TEST CONTROL
 	 *	3) TESTSUITE      - extensive set of tests with heavy settings. 
 	 *
	 */
	private static final int     QUICK_SWEEP_FOLDS =      3; // quick k setter for all QUICK_SWEEP tests

	// Dataset file paths
	public static final String DATASET_1_PATH = "datasets/dataSet1.csv";
	public static final String DATASET_2_PATH = "datasets/dataSet2.csv";

	// KNN tests
	private static final boolean RUN_KNN_ORIGINAL_SPLIT = false;
	private static final boolean RUN_KNN_QUICK_SWEEP =    false;
	private static final boolean RUN_KNN_TESTSUITE =      false;

	// MLP tests
	private static final boolean RUN_MLP_ORIGINAL_SPLIT = false;
	private static final boolean RUN_MLP_QUICK_SWEEP =    false;
	private static final boolean RUN_MLP_TESTSUITE =      false;

	// SVM tests
	private static final boolean RUN_SVM_ORIGINAL_SPLIT = false;
	private static final boolean RUN_SVM_QUICK_SWEEP =    true;
	private static final boolean RUN_SVM_TESTSUITE =      false;

	// RandomForest test
	private static final boolean RUN_RF_ORIGINAL_SPLIT =  false;

	public static void main(String[] args) {

		//		System.out.println("Working directory = " + System.getProperty("user.dir")); // useful for data load debugging
		TestSuite tests = new TestSuite(new DataLoader(), QUICK_SWEEP_FOLDS);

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
		
		System.out.println("- Completed --");
	}
}
