package digit_classification.data;

// Single source of truth! Keeps data and and labels together. Nice and clear.
public class Dataset {

	public final double[][] data;
	public final int[] labels;
	
	public Dataset(double[][] data, int[] labels) {
		
		// TODO check if data and labels have equal length!
		this.data = data;
		this.labels = labels;
	}
	
	
	@Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("Dataset preview (5 rows of ").append(labels.length).append("):\n");
        int rowsToShow = Math.min(5, data.length); // show max 5 rows
        for (int i = 0; i < rowsToShow; i++) {
            sb.append(i).append(": ");
            sb.append('[');
            for (int j = 0; j < data[i].length; j++) {
                if (j > 0) {
                    sb.append(", ");
                }
                sb.append(data[i][j]);
            }
            sb.append(']');
            sb.append(" -> label: ").append(labels[i]).append("\n");
        }
        return sb.toString();
    }
}
