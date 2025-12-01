package digit_classification.models;

import java.util.Random;

import digit_classification.Classifier;
import digit_classification.data.Dataset;

/**
 *
 *
 * 
 */
public class GeneticAlgorithm implements Classifier {

	private static final int POPULATION_SIZE = 30;
	private static final int GENERATIONS = 40;
	private static final double MUTATION_RATE = 0.05;
	private static final double CROSSOVER_RATE = 0.7;

	private final Random random = new Random(42);
	private double[][] trainingData;
	private int[] trainingLabels;
	private int featureCount;
	private double[] bestChromosome;

	@Override
	public void fit(Dataset trainingSet) {
		if (trainingSet == null || trainingSet.data == null || trainingSet.data.length == 0) {
			throw new IllegalArgumentException("Training dataset is empty");
		}
		this.trainingData = trainingSet.data;
		this.trainingLabels = trainingSet.labels;
		this.featureCount = trainingSet.data[0].length;

		int chromosomeLength = featureCount * 10; // weights for each class (bias omitted for simplicity)
		double[][] population = new double[POPULATION_SIZE][chromosomeLength];
		for (int i = 0; i < POPULATION_SIZE; i++) {
			for (int gene = 0; gene < chromosomeLength; gene++) {
				population[i][gene] = random.nextDouble() * 2 - 1; // [-1, 1]
			}
		}

		for (int generation = 0; generation < GENERATIONS; generation++) {
			double[] fitness = evaluateFitness(population);
			population = evolve(population, fitness);
		}

		double bestFitness = Double.NEGATIVE_INFINITY;
		for (double[] chromosome : population) {
			double fitness = evaluateChromosome(chromosome);
			if (fitness > bestFitness) {
				bestFitness = fitness;
				bestChromosome = chromosome.clone();
			}
		}
	}

	@Override
	public int predictOne(double[] digitArray) {
		if (bestChromosome == null) {
			throw new IllegalStateException("GeneticAlgorithm has not been trained yet");
		}
		int bestLabel = 0;
		double bestScore = Double.NEGATIVE_INFINITY;
		for (int label = 0; label < 10; label++) {
			double score = 0;
			int offset = label * featureCount;
			for (int i = 0; i < featureCount; i++) {
				score += bestChromosome[offset + i] * digitArray[i];
			}
			if (score > bestScore) {
				bestScore = score;
				bestLabel = label;
			}
		}
		return bestLabel;
	}

	private double[] evaluateFitness(double[][] population) {
		double[] fitness = new double[POPULATION_SIZE];
		for (int i = 0; i < POPULATION_SIZE; i++) {
			fitness[i] = evaluateChromosome(population[i]);
		}
		return fitness;
	}

	private double evaluateChromosome(double[] chromosome) {
		int correct = 0;
		for (int sampleIndex = 0; sampleIndex < trainingData.length; sampleIndex++) {
			int label = trainingLabels[sampleIndex];
			int prediction = predictWithChromosome(chromosome, trainingData[sampleIndex]);
			if (prediction == label) correct++;
		}
		return correct / (double) trainingData.length;
	}

	private double[][] evolve(double[][] population, double[] fitness) {
		double[][] newPopulation = new double[POPULATION_SIZE][population[0].length];

		for (int i = 0; i < POPULATION_SIZE; i++) {
			double[] parentA = select(population, fitness);
			double[] parentB = select(population, fitness);
			double[] child = crossover(parentA, parentB);
			mutate(child);
			newPopulation[i] = child;
		}
		return newPopulation;
	}

	private double[] select(double[][] population, double[] fitness) {
		int index = random.nextInt(POPULATION_SIZE);
		return population[index];
	}

	private double[] crossover(double[] parentA, double[] parentB) {
		if (random.nextDouble() > CROSSOVER_RATE) {
			return parentA.clone();
		}
		double[] child = parentA.clone();
		int point = random.nextInt(parentA.length);
		for (int i = point; i < parentA.length; i++) {
			child[i] = parentB[i];
		}
		return child;
	}

	private void mutate(double[] chromosome) {
		for (int i = 0; i < chromosome.length; i++) {
			if (random.nextDouble() < MUTATION_RATE) {
				chromosome[i] += random.nextGaussian() * 0.1;
			}
		}
	}

	private int predictWithChromosome(double[] chromosome, double[] sample) {
		int bestLabel = 0;
		double bestScore = Double.NEGATIVE_INFINITY;
		for (int label = 0; label < 10; label++) {
			double score = 0;
			int offset = label * featureCount;
			for (int i = 0; i < featureCount; i++) {
				score += chromosome[offset + i] * sample[i];
			}
			if (score > bestScore) {
				bestScore = score;
				bestLabel = label;
			}
		}
		return bestLabel;
	}
}
