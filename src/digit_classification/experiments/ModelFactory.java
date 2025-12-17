package digit_classification.experiments;

import digit_classification.Classifier;

/*
 * Functional interface so sweeps can instantiate models lazily once the ParameterSet is known.
 * This indirection lets Main wire lambdas that capture hyperparameter grids without exposing the
 * concrete constructor signatures to the generic Evaluator.
 */
@FunctionalInterface
public interface ModelFactory {
	Classifier create(ParameterSet params);
}
