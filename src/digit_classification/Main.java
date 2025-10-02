package digit_classification;

import digit_classification.data.DataLoader;
import digit_classification.data.Dataset;
import digit_classification.models.KNN;

public class Main {

	public static void main(String[] args) {
//		System.out.println("Working directory = " + System.getProperty("user.dir"));
		
		DataLoader dataLoader = new DataLoader();
		System.out.println(dataLoader.getTestDataset());
		
		KNN knn = new KNN();
		
		// single item test
//		knn.fit(dataLoader.getTrainingDataset());
//		int testResult = knn.predictOne(dataLoader.getTestDataset().data[1]);
//		System.out.println("test result: " + testResult);
		
		
		// whole dataset test
		double accuracyTest1 = Evaluator.accuracyTest(knn, dataLoader.getTrainingDataset(), dataLoader.getTestDataset());
		System.out.println("accuracy test: " + accuracyTest1);
		
		
		
		
		
		System.out.println("-- Completed --");
	}
	
	
	
	// bonus TODO generate MNIST digit with genetinc algorithms and use classifiers as fitness function!
	// 
	//  TODO idea create a dataManager class that will combine two datasets and allow cross validation on all the data (not just 50/50 split)
	// some scaling methods in the datasets
}