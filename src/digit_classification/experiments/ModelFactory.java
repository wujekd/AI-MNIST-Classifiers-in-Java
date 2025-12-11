/*
 * Functional interface so sweeps can instantiate models lazily once the ParameterSet is known.
 * This indirection lets Main wire lambdas that capture hyperparameter grids without exposing the
 * concrete constructor signatures to the generic Evaluator.
 */
package digit_classification.experiments;

import digit_classification.Classifier;

@FunctionalInterface
public interface ModelFactory {
	// Called once per parameter combo to produce a configured classifier instance.
	Classifier create(ParameterSet params);
}
