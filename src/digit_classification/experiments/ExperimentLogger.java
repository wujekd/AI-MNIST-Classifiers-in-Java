package digit_classification.experiments;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDate;

public final class ExperimentLogger {

	private ExperimentLogger() {}

	public static void logConsole(String modelName, ParameterSet params, String foldLabel, double accuracy, double durationSeconds) {
		System.out.printf("%s %s accuracy=%.4f time=%.2fs params=%s%n",
				modelName,
				foldLabel,
				accuracy,
				durationSeconds,
				paramsToString(params));
	}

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

	private static String paramsToString(ParameterSet params) {
		StringBuilder builder = new StringBuilder();
		for (int i = 0; i < params.size(); i++) {
			if (i > 0) builder.append(", ");
			builder.append(params.keyAt(i))
					.append("=")
					.append(params.valueAt(i));
		}
		return builder.toString();
	}
}
