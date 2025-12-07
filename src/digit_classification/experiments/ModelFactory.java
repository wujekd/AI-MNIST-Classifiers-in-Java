package digit_classification.experiments;

import digit_classification.Classifier;

@FunctionalInterface
public interface ModelFactory {
	Classifier create(ParameterSet params);
}
