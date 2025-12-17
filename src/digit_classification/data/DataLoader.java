package digit_classification.data;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Scanner;

import digit_classification.Main;

/*
 * 		▗▄▄▄   ▗▄▖▗▄▄▄▖▗▄▖     ▗▖    ▗▄▖  ▗▄▖ ▗▄▄▄  ▗▄▄▄▖▗▄▄▖ 
 *		▐▌  █ ▐▌ ▐▌ █ ▐▌ ▐▌    ▐▌   ▐▌ ▐▌▐▌ ▐▌▐▌  █ ▐▌   ▐▌ ▐▌
 *		▐▌  █ ▐▛▀▜▌ █ ▐▛▀▜▌    ▐▌   ▐▌ ▐▌▐▛▀▜▌▐▌  █ ▐▛▀▀▘▐▛▀▚▖
 *		▐▙▄▄▀ ▐▌ ▐▌ █ ▐▌ ▐▌    ▐▙▄▄▖▝▚▄▞▘▐▌ ▐▌▐▙▄▄▀ ▐▙▄▄▖▐▌ ▐▌
 * 
 * Loads the MNIST CSV splits into immutable Dataset objects.
 * 
 */
public class DataLoader {

	// Loaded datasets
	private Dataset trainingDataset;  // First dataset loaded from DATASET_1_PATH
	private Dataset testDataset;      // Second dataset loaded from DATASET_2_PATH
	
	public DataLoader() {
		this.trainingDataset = loadDataset(Main.DATASET_1_PATH);
		this.testDataset = loadDataset(Main.DATASET_2_PATH);
	}
	
	/**
	 * Parses a CSV file into a Dataset with feature vectors and labels.
	 * Each row contains comma-separated pixel values followed by the digit label.
	 */
	private Dataset loadDataset(String path) {
		try (Scanner scanner = new Scanner(new File(path))){
			
			ArrayList<double[]> dataList = new ArrayList<>();
			ArrayList<Integer> indexesList = new ArrayList<>();
			// Parse each CSV row into a dense double[] pixel vector and save the trailing label.
			while (scanner.hasNextLine()) {
				String line = scanner.nextLine();
				String[] parts = line.split(",");
				double[] row = new double[parts.length -1];
				for (int value=0; value < row.length -1; value++) {
					row[value] = Integer.parseInt(parts[value].trim());
				}
				int index = Integer.parseInt(parts[parts.length - 1].trim());
				dataList.add(row);
				indexesList.add(index);
			}
			scanner.close();

			double[][] data = dataList.toArray(new double[0][]);
	        int[] indexes = indexesList.stream().mapToInt(Integer::intValue).toArray();

			
			return new Dataset(data, indexes);
			
		} catch (IOException error) {
			throw new RuntimeException("Failed to load: " + path, error);
		}
	}
	
	// Data getters
	public Dataset getTrainingDataset() {
		return trainingDataset;
	}
	public Dataset getTestDataset() {
		return testDataset;
	}
	
}
