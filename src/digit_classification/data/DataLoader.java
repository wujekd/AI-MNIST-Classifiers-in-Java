package digit_classification.data;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Scanner;
import java.io.File;

public class DataLoader {
	private Dataset trainingDataset;
	private Dataset testDataset;
	final String filePath1 = "datasets/dataSet1.csv";
	final String filePath2 = "datasets/dataSet2.csv";
	
	public DataLoader() {
		this.trainingDataset = loadDataset(filePath1);
		this.testDataset = loadDataset(filePath2);
	}
	
	private Dataset loadDataset(String path) {
		try (Scanner scanner = new Scanner(new File(path))){
			
			List<double[]> dataList = new ArrayList<>();
			List<Integer> indexesList = new ArrayList<>();
			while (scanner.hasNextLine()) {
				String line = scanner.nextLine();
				String[] parts = line.split(",");
				double[] row = new double[parts.length -1];
				for (int i=0; i < row.length -1; i++) {
					row[i] = Integer.parseInt(parts[i].trim());
				}
				int index = Integer.parseInt(parts[parts.length - 1].trim());
				dataList.add(row);
				indexesList.add(index);
			}
			scanner.close();

			double[][] data = dataList.toArray(new double[0][]);
	        int[] indexes = indexesList.stream().mapToInt(Integer::intValue).toArray();

			
			return new Dataset(data, indexes);
			
		} catch (IOException e) {
			throw new RuntimeException("Failed to load: " + path, e);
		}
	}
	
	public Dataset getTrainingDataset() {
		return trainingDataset;
	}
	
	public Dataset getTestDataset() {
		return testDataset;
	}
	
}