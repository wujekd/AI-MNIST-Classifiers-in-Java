package digit_classification.data;

/*
 *  Single source of truth! Keeps data and and labels together. 
 */
public class Dataset {

	public final double[][] data;   // 2D array of feature vectors (samples × features)
	public final int[] labels;      // Ground truth class labels aligned with data rows
	
	public Dataset(double[][] data, int[] labels) {
		this.data = data;
		this.labels = labels;
	}
	
	
	@Override
    public String toString() {
        StringBuilder previewBuilder = new StringBuilder();
        previewBuilder.append("Dataset preview (5 rows of ").append(labels.length).append("):\n");
        int rowsToShow = Math.min(5, data.length);
        for (int rowIndex = 0; rowIndex < rowsToShow; rowIndex++) {
            previewBuilder.append(rowIndex).append(": ");
            previewBuilder.append('[');
            for (int featureIndex = 0; featureIndex < data[rowIndex].length; featureIndex++) {
                if (featureIndex > 0) {
                    previewBuilder.append(", ");
                }
                previewBuilder.append(data[rowIndex][featureIndex]);
            }
            previewBuilder.append(']');
            previewBuilder.append(" -> label: ").append(labels[rowIndex]).append("\n");
        }
        return previewBuilder.toString();
    }
}
