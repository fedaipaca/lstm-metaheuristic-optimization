# Meta-Heuristic Optimization for LSTM Model

## Project Overview

This project aims to optimize the hyperparameters of an LSTM model using Genetic Algorithm (GA) and Particle Swarm Optimization (PSO). The model is designed for text classification tasks, and the optimization process seeks to improve the model's accuracy by fine-tuning various hyperparameters.

## Key Concepts

### Long Short-Term Memory (LSTM)
Long Short-Term Memory (LSTM) is a type of recurrent neural network (RNN) capable of learning long-term dependencies. Think of it like a human's short-term memory; it remembers important information from the past to make better sense of the present, which is great for understanding text or predicting trends.

### Meta-heuristic Optimization
A meta-heuristic is a high-level procedure designed to find a sufficiently good solution to an optimization problem. It's like having a smart strategy for a hard puzzle—instead of trying every option, you use a clever approach to find a good solution -but maybe not the best solution- quickly.

### Genetic Algorithm (GA)
The Genetic Algorithm is a meta-heuristic inspired by the process of natural selection. It mimics evolution by "breeding" the best solutions to create even better ones. Over generations, these solutions evolve toward the best possible answer.

### Particle Swarm Optimization (PSO)
Particle Swarm Optimization is a computational method that optimizes a problem by iteratively improving candidate solutions. It's inspired by a swarm of bees searching for flowers; each "particle" explores on its own but also learns from the best-performing particles, helping the whole group move toward the best solution.

## Dependencies and Setup

The project relies on the following libraries:

- `random`
- `numpy`
- `pandas`
- `tensorflow`
- `scikit-learn`
- `re`
- `mealpy`

### Environment Setup

**For Apple Silicon (M1/M2) users:**

You can use the provided `tensorflow-apple.yml` file to create a conda environment with all the necessary dependencies.

```bash
conda env create -f hate-speech-detection-tr/tensorflow-apple.yml
conda activate tensorflow
```

**For other users:**

You can install the required packages using pip:

```bash
pip install numpy pandas tensorflow scikit-learn mealpy
```

## Data Loading and Preprocessing

### `load_data(filepath, frac=None)`

This function loads the dataset from a specified file path and optionally samples a fraction of the data.

### `clean_text(text)`

This function cleans the input text by removing unwanted characters, URLs, and non-ASCII characters.

### `prepare_data(df, num_words=5000, maxlen=200)`

This function prepares the data for training by tokenizing the text, padding sequences, and encoding labels. It splits the data into training and testing sets.

## Model Building

### `build_model(individual, vocab_size=5000, embedding_output_dim=128, sequence_length=200)`

This function builds an LSTM model based on the hyperparameters specified in the `individual` dictionary. The model includes embedding, LSTM, dropout, and dense layers.

## Fitness Evaluation

### `fitness(model, X_train, y_train, X_test, y_test, batch_size)`

This function evaluates the fitness of a model by training it and measuring its accuracy on the test set. Early stopping is used to prevent overfitting.

## Genetic Algorithm

### `tournament_selection(population, k=5)`

This function selects the best individual from a randomly chosen subset of the population.

### `crossover(parent1, parent2, crossover_prob=0.3)`

This function performs crossover between two parent individuals to produce offspring.

### `mutate(individual, hyperparameter_space, mutation_prob=0.05)`

This function mutates an individual's hyperparameters with a certain probability.

### `genetic_algorithm(X_train, y_train, X_test, y_test, hyperparameter_space, pop_size, generations, vocab_size, embedding_output_dim, sequence_length)`

This function runs the genetic algorithm to optimize the hyperparameters. It iterates through generations, selecting, crossing over, and mutating individuals to find the best hyperparameters.

## Particle Swarm Optimization

### `pso_optimization(X_train, y_train, X_test, y_test, hyperparameter_space, pop_size, iterations, vocab_size, embedding_output_dim, sequence_length)`

This function runs the PSO algorithm to optimize the hyperparameters. It defines a fitness function and uses the `OriginalPSO` class from the `mealpy` library to find the best hyperparameters.

## Experiment Execution

### `run_experiment(filepath, frac, total_runs, debug_mode=False)`

This function runs the entire experiment, including data loading, preprocessing, and optimization using both GA and PSO. It prints the best hyperparameters and their corresponding accuracies.

## Example Usage

The main experiment is run from the `Meta_Heuristic-v1.ipynb` notebook. You can run the experiment by executing the cells in the notebook. The following is an example of how to run the experiment in a debug mode:

```python
run_experiment('../data/processed/combined_tr_tweets.tsv', frac=0.01, total_runs=100, debug_mode=True)
```

## Results
Due to computational resource limitations, the experiment was run with a small subset of data and a limited hyperparameter space. The following results were obtained from a sanity check run:

### Genetic Algorithm (GA)
| Parameter         | Value  |
|-------------------|--------|
| Generations       | 10     |
| learning_rate     | 0.01   |
| batch_size        | 32     |
| num_lstm_layers   | 1      |
| num_lstm_units    | 50     |
| dropout_rate      | 0.5    |
| optimizer         | adam   |
| **Best Accuracy** | **0.7692** |

### Particle Swarm Optimization (PSO)
| Parameter         | Value  |
|-------------------|--------|
| Iterations        | 10     |
| learning_rate     | 0.01   |
| batch_size        | 32     |
| num_lstm_layers   | 1      |
| num_lstm_units    | 50     |
| dropout_rate      | 0.5    |
| optimizer         | adam   |
| **Best Accuracy** | **0.7692** |

## Issues Faced
- **TensorFlow on Apple Silicon:** Setting up TensorFlow on new ARM processors (like the M2) was challenging.
- **Computational Time:** The full experiment was time-consuming, which necessitated a reduction in the dataset size and hyperparameter search space for the sanity run.

## Conclusion

This project demonstrates the use of meta-heuristic algorithms (GA and PSO) to optimize the hyperparameters of an LSTM model for text classification. The approach can be extended to other types of models and datasets to achieve better performance through hyperparameter tuning.

