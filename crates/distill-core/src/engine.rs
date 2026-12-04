use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};

use crate::ast::*;
use crate::config::{Config, ConfigError, Fitness};
use crate::dataset::Dataset;

#[derive(Clone, Debug)]
pub struct Individual {
    node: Node,
    fitness: f64,
    complexity: usize,
}

impl Individual {
    pub fn new(node: Node) -> Self {
        let complexity = node.count();
        Self {
            node,
            fitness: f64::INFINITY,
            complexity,
        }
    }
    pub fn evaluate_fitness(&mut self, dataset: &Dataset, fit: &Fitness) {
        let n = dataset.outputs.len() as f64;
        let errs = dataset
            .inputs
            .iter()
            .zip(dataset.outputs.iter())
            .map(|(i, o)| self.node.evaluate(i) - o)
            .collect::<Vec<f64>>();
        let mean_of = |f: fn(f64) -> f64| errs.iter().map(|&e| f(e)).sum::<f64>() / n;
        let score = match fit {
            Fitness::Mse => mean_of(|e| e * e),
            Fitness::Mae => mean_of(|e| e.abs()),
            Fitness::LogAbsErr => mean_of(|e| (1.0 + e.abs()).ln()),
            Fitness::RSquared => {
                let mean_y = dataset.outputs.iter().sum::<f64>() / n;
                let ss_tot = dataset
                    .outputs
                    .iter()
                    .map(|o| {
                        let e = o - mean_y;
                        e * e
                    })
                    .sum::<f64>();
                (n * mean_of(|e| e * e)) / ss_tot
            }
        };
        self.fitness = if score.is_finite() {
            score
        } else {
            f64::INFINITY
        };
    }
}

pub struct Engine {
    config: Config,
    dataset: Dataset,
    rng: StdRng,
    population: Vec<Individual>,
    generation: usize,
}

impl Engine {
    pub fn new(mut config: Config, dataset: Dataset) -> Result<Engine, ConfigError> {
        config.validate()?;
        let seed = config.seed.unwrap_or_else(rand::random);
        config.seed = Some(seed);
        let mut rng = StdRng::seed_from_u64(seed);
        let population = Self::ramped_half_n_half(&config, &dataset, &mut rng);
        Ok(Engine {
            config,
            dataset,
            rng,
            population,
            generation: 0,
        })
    }

    pub fn step(&mut self) {
        // evaluate population
        // stats
        // update_pareto
        // is done?
        // next_population
        // gen += 1
        todo!()
    }

    pub fn evaluate_population(&mut self) {
        self.population
            .par_iter_mut()
            .for_each(|ind| ind.evaluate_fitness(&self.dataset, &self.config.fitness));
    }

    fn ramped_half_n_half(config: &Config, dataset: &Dataset, rng: &mut StdRng) -> Vec<Individual> {
        let depths = config.max_depth - 1;
        let generator = TreeGenerator::new(
            config.ops.clone(),
            config.const_range.clone(),
            dataset.vars_count(),
        );
        (0..config.population_size)
            .map(|i| {
                let depth = 2 + i % depths;
                let method = if (i / depths) % 2 == 0 {
                    TreeGenMethod::Full
                } else {
                    TreeGenMethod::Grow
                };
                Individual::new(generator.generate(rng, method, depth))
            })
            .collect()
    }

    fn best(&self) -> &Individual {
        self.population
            .iter()
            .min_by(|current, next| {
                current
                    .fitness
                    .total_cmp(&next.fitness)
                    .then(current.complexity.cmp(&next.complexity))
            })
            .expect("population is never empty")
    }

    pub fn report(&self) -> Report {
        let generation = self.generation;
        let done = self.is_done();
        let best = self.best();
        let best_fitness = best.fitness;
        let population_finite_fitnesses = self
            .population
            .iter()
            .map(|i| i.fitness)
            .filter(|f| f.is_finite())
            .collect::<Vec<f64>>();
        let mean_fitness = if population_finite_fitnesses.is_empty() {
            f64::INFINITY
        } else {
            population_finite_fitnesses.iter().sum::<f64>()
                / population_finite_fitnesses.len() as f64
        };
        let best_complexity = best.complexity;
        let best_ind = best.node.to_string();
        Report {
            generation,
            done,
            best_fitness,
            mean_fitness,
            best_complexity,
            best_ind,
        }
    }

    fn is_done(&self) -> bool {
        self.generation >= self.config.max_generations
            || self.best().fitness <= self.config.target_fitness
    }
}

pub struct Report {
    pub generation: usize,
    pub done: bool, // true -> done, false -> running
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub best_complexity: usize,
    pub best_ind: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{BinaryOp, Node};

    #[test]
    fn show_population() {
        let mut engine = Engine::new(
            Config {
                population_size: 10,
                seed: Some(1),
                ..Default::default()
            },
            linear_dataset(),
        )
        .unwrap();
        engine.evaluate_population();
        for ind in &engine.population {
            println!(
                "{:>12.4}  {}  (depth {}, size {})",
                ind.fitness,
                ind.node,
                ind.node.depth(),
                ind.complexity
            );
        }
    }

    #[test]
    fn test_fitness_evaluate_exact() {
        let dataset = linear_dataset();

        // 2.0 * x
        let tree = Node::binary(BinaryOp::Mul, Node::Const(2.0), Node::Var(0));
        let mut ind = Individual::new(tree);
        ind.evaluate_fitness(&dataset, &Fitness::Mse);

        assert_eq!(ind.fitness, 0.0);
    }

    #[test]
    fn test_fitness_evaluate_imperfect() {
        // [2.0, 4.0, 6.0]
        let dataset = linear_dataset();

        // Model x -> predictions: [1.0, 2.0, 3.0]
        // Errors (2-1)^2 = 1, (4-2)^2 = 4, (6-3)^2 = 9
        // MSE = (1 + 4 + 9) / 3 = 14 / 3 ~ 4.6666667
        let tree = Node::Var(0);
        let mut ind = Individual::new(tree);
        ind.evaluate_fitness(&dataset, &Fitness::Mse);

        let expected_mse = 14.0 / 3.0;
        assert!(
            (ind.fitness - expected_mse).abs() < 1e-9,
            "Expected {}, got {}",
            expected_mse,
            ind.fitness
        );
    }

    const ALL_FITNESS: [Fitness; 4] = [
        Fitness::Mse,
        Fitness::Mae,
        Fitness::LogAbsErr,
        Fitness::RSquared,
    ];

    /// y = 2x on x = 1, 2, 3
    fn linear_dataset() -> Dataset {
        Dataset::new(
            &["x"],
            vec![vec![1.0], vec![2.0], vec![3.0]],
            "y",
            vec![2.0, 4.0, 6.0],
        )
        .expect("valid dataset")
    }

    fn fitness_of(tree: Node, fit: Fitness) -> f64 {
        let mut ind = Individual::new(tree);
        ind.evaluate_fitness(&linear_dataset(), &fit);
        ind.fitness
    }

    #[test]
    fn test_evaluate_fitness_ideal() {
        // 2x fits y = 2x exactly, every metric must be 0
        for fit in ALL_FITNESS {
            let tree = Node::binary(BinaryOp::Mul, Node::Const(2.0), Node::Var(0));
            assert_eq!(fitness_of(tree, fit), 0.0, "{fit:?}");
        }
    }

    #[test]
    fn test_evaluate_fitness_known_values() {
        // formula x on y = [2, 4, 6] gives errors [-1, -2, -3]
        // MSE  = (1 + 4 + 9) / 3
        // MAE  = (1 + 2 + 3) / 3
        // LAE  = (ln 2 + ln 3 + ln 4) / 3
        // 1-R2 = SSE / SS_tot = 14 / 8, mean y = 4, SS_tot = 4 + 0 + 4
        let cases = [
            (Fitness::Mse, 14.0 / 3.0),
            (Fitness::Mae, 2.0),
            (
                Fitness::LogAbsErr,
                (2.0_f64.ln() + 3.0_f64.ln() + 4.0_f64.ln()) / 3.0,
            ),
            (Fitness::RSquared, 14.0 / 8.0),
        ];
        for (fit, expected) in cases {
            let got = fitness_of(Node::Var(0), fit);
            assert!(
                (got - expected).abs() < 1e-12,
                "{fit:?}: expected {expected}, got {got}"
            );
        }
    }

    #[test]
    fn test_evaluate_fitness_inf_tree() {
        let overflow = || Node::binary(BinaryOp::Mul, Node::Const(1e300), Node::Const(1e300));
        for fit in ALL_FITNESS {
            assert_eq!(fitness_of(overflow(), fit), f64::INFINITY, "inf, {fit:?}");
            let nan = Node::unary(UnaryOp::Sin, overflow());
            assert_eq!(fitness_of(nan, fit), f64::INFINITY, "NaN, {fit:?}");
        }
    }

    #[test]
    fn test_evaluate_fitness_better_is_lower() {
        for fit in ALL_FITNESS {
            let close = Node::binary(
                BinaryOp::Add,
                Node::binary(BinaryOp::Mul, Node::Const(2.0), Node::Var(0)),
                Node::Const(0.1),
            );
            let far = Node::Var(0);
            assert!(fitness_of(close, fit) < fitness_of(far, fit), "{fit:?}");
        }
    }
}
