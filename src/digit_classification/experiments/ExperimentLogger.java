package digit_classification.experiments;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDate;

/**
 * Logging utility consumed by every sweep/test.
 */
public final class ExperimentLogger {

	private ExperimentLogger() {}

	/**
	 * Prints a formatted result line to the console for human monitoring.
	 */
	public static void logConsole(String modelName, ParameterSet params, String foldLabel, double accuracy, double durationSeconds) {
		System.out.printf("%s %s accuracy=%.4f time=%.2fs params=%s%n",
				modelName,
				foldLabel,
				accuracy,
				durationSeconds,
				paramsToString(params));
	}

	/**
	 * Appends a result row to the specified CSV file, creating it with headers if needed.
	 */
	public static void logCsv(String fileName, String modelName, ParameterSet params, String foldLabel, double accuracy, double durationSeconds) {
		Path path = Path.of(fileName);
		try {
			if (!Files.exists(path)) {
				String header = "date,model,fold,params,accuracy,duration_seconds%n".formatted();
				Files.writeString(path, header);
			}
			String line = String.format("%s,%s,%s,\"%s\",%.6f,%.2f%n",
					LocalDate.now(),
					modelName,
					foldLabel,
					paramsToString(params),
					accuracy,
					durationSeconds);
			Files.writeString(path, line, StandardOpenOption.APPEND);
		} catch (IOException e) {
			throw new RuntimeException("Failed to log results to " + fileName, e);
		}
	}

	/**
	 * Converts a ParameterSet to a human-readable key=value string.
	 */
	private static String paramsToString(ParameterSet params) {
		StringBuilder paramStringBuilder = new StringBuilder();
		for (int paramIndex = 0; paramIndex < params.size(); paramIndex++) {
			if (paramIndex > 0) {
				paramStringBuilder.append(", ");
			}
			paramStringBuilder.append(params.keyAt(paramIndex))
					.append("=")
					.append(params.valueAt(paramIndex));
		}
		return paramStringBuilder.toString();
	}
}
