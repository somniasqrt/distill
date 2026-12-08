use std::collections::HashSet;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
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
    generator: TreeGenerator,
    population: Vec<Individual>,
    generation: usize,
}

impl Engine {
    pub fn new(mut config: Config, dataset: Dataset) -> Result<Engine, ConfigError> {
        config.validate()?;
        let seed = config.seed.unwrap_or_else(rand::random);
        config.seed = Some(seed);
        let mut rng = StdRng::seed_from_u64(seed);
        let generator = TreeGenerator::new(
            config.ops.clone(),
            config.const_range.clone(),
            dataset.vars_count(),
        );
        let population = Self::ramped_half_n_half(&config, &generator, &mut rng);
        Ok(Engine {
            config,
            dataset,
            rng,
            generator,
            population,
            generation: 0,
        })
    }

    pub fn step(&mut self) -> Report {
        self.evaluate_population();
        let report = self.report();
        if report.done {
            return report;
        }
        self.next_population();
        self.generation += 1;
        report
    }

    pub fn evaluate_population(&mut self) {
        self.population
            .par_iter_mut()
            .for_each(|ind| ind.evaluate_fitness(&self.dataset, &self.config.fitness));
    }

    fn next_population(&mut self) {
        self.population.sort_by(compare);
        let n = self.population.len();
        let e = self.config.elite_count();
        let k = self.config.tournament_k();
        let n_vars = self.dataset.vars_count();
        let elite = self.population[..e].to_vec();
        let mut next = elite;

        let max_depth = self.config.max_depth;

        next.extend((0..(n - e)).map(|_| {
            let idx = tournament(&mut self.rng, n, k);
            let mut chosen = self.population[idx].clone();
            if self.rng.random_bool(self.config.p_cross) {
                let donor = &self.population[tournament(&mut self.rng, n, k)].node;
                crossover(&mut chosen.node, donor, max_depth, &mut self.rng);
            }
            if self.rng.random_bool(self.config.p_mut) {
                if self.rng.random_bool(0.5) {
                    mutate(&mut chosen.node, &self.config.ops, n_vars, &mut self.rng);
                } else {
                    subtree_mutate(&mut chosen.node, &self.generator, max_depth, &mut self.rng);
                }
            }
            Individual::new(chosen.node)
        }));
        self.population = next;
    }

    fn ramped_half_n_half(
        config: &Config,
        generator: &TreeGenerator,
        rng: &mut StdRng,
    ) -> Vec<Individual> {
        let depths = config.max_depth - 1;
        (0..config.population_size)
            .map(|i| {
                let depth = 2 + i % depths;
                let method = if (i / depths).is_multiple_of(2) {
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
            .min_by(|a, b| compare(a, b))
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
        let top = self.top_models(self.config.top_n);
        Report {
            generation,
            done,
            best_fitness,
            mean_fitness,
            best_complexity,
            best_ind,
            top,
        }
    }

    fn top_models(&self, n: usize) -> Vec<Model> {
        let mut sorted: Vec<&Individual> = self
            .population
            .iter()
            .filter(|i| i.fitness.is_finite())
            .collect();
        sorted.sort_by(|a, b| compare(a, b));
        let mut seen = HashSet::new();
        sorted
            .into_iter()
            .filter(|i| seen.insert(i.node.to_string()))
            .take(n)
            .map(|i| Model {
                node: i.node.clone(),
                fitness: i.fitness,
                complexity: i.complexity,
            })
            .collect()
    }

    fn is_done(&self) -> bool {
        self.config.max_generations.is_some_and(|m| self.generation >= m)
            || self.best().fitness <= self.config.target_fitness
    }
}
fn mutate(node: &mut Node, ops: &OperatorSet, n_vars: usize, rng: &mut StdRng) {
    let i = rng.random_range(0..node.count());
    let target = node.get_subtree_mut(i);
    match target {
        Node::Var(v) => *v = rng.random_range(0..n_vars),
        Node::Const(c) => *c += *c * rng.random_range(-1.0..1.0),
        Node::Unary(unary_op, _) => *unary_op = ops.unary[rng.random_range(0..ops.unary.len())],
        Node::Binary(binary_op, _, _) => {
            *binary_op = ops.binary[rng.random_range(0..ops.binary.len())]
        }
    }
}

fn tournament(rng: &mut StdRng, n: usize, k: usize) -> usize {
    (0..k)
        .map(|_| rng.random_range(0..n))
        .min()
        .expect("k >= 2")
}

fn crossover(child: &mut Node, donor: &Node, max_depth: usize, rng: &mut StdRng) {
    let i = rng.random_range(0..child.count());
    let j = rng.random_range(0..donor.count());
    let mut candidate = child.clone();
    candidate.replace_subtree(i, donor.get_subtree(j).clone());
    if candidate.depth() <= max_depth {
        *child = candidate;
    }
}

fn subtree_mutate(node: &mut Node, generator: &TreeGenerator, max_depth: usize, rng: &mut StdRng) {
    let i = rng.random_range(0..node.count());
    let depth = rng.random_range(1..=3);
    let fresh = generator.generate(rng, TreeGenMethod::Grow, depth);
    let mut candidate = node.clone();
    candidate.replace_subtree(i, fresh);
    if candidate.depth() <= max_depth {
        *node = candidate;
    }
}

fn compare(a: &Individual, b: &Individual) -> std::cmp::Ordering {
    a.fitness
        .total_cmp(&b.fitness)
        .then(a.complexity.cmp(&b.complexity))
}

pub struct Report {
    pub generation: usize,
    pub done: bool, // true -> done, false -> running
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub best_complexity: usize,
    pub best_ind: String,
    pub top: Vec<Model>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub node: Node,
    pub fitness: f64,
    pub complexity: usize,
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

    #[test]
    fn test_report_top_models() {
        let mut engine = Engine::new(
            Config {
                population_size: 100,
                seed: Some(7),
                top_n: 5,
                ..Default::default()
            },
            linear_dataset(),
        )
        .unwrap();
        let report = engine.step();
        let top = &report.top;
        assert!(top.len() <= 5);
        assert_eq!(top[0].fitness, report.best_fitness);
        for pair in top.windows(2) {
            assert!(pair[0].fitness <= pair[1].fitness);
        }
        let formulas: HashSet<String> = top.iter().map(|m| m.node.to_string()).collect();
        assert_eq!(formulas.len(), top.len());
    }

    /// y = x^2 + 1 on x = -2.0, -1.5, ..., 2.0
    fn quadratic_dataset() -> Dataset {
        let xs: Vec<f64> = (0..9).map(|i| -2.0 + 0.5 * i as f64).collect();
        Dataset::new(
            &["x"],
            xs.iter().map(|&x| vec![x]).collect(),
            "y",
            xs.iter().map(|&x| x * x + 1.0).collect(),
        )
        .expect("valid dataset")
    }

    #[test]
    fn test_evolution_best_never_gets_worse() {
        // elitism carries the best individual over unchanged,
        // so the best fitness must never increase between generations
        let mut engine = Engine::new(
            Config {
                population_size: 200,
                max_generations: Some(50),
                seed: Some(42),
                ..Default::default()
            },
            quadratic_dataset(),
        )
        .unwrap();

        let mut prev = f64::INFINITY;
        loop {
            let report = engine.step();
            if report.generation % 5 == 0 || report.done {
                println!(
                    "gen {:>3}  best {:>10.5}  mean {:>12.3}  size {:>2}  {}",
                    report.generation,
                    report.best_fitness,
                    report.mean_fitness,
                    report.best_complexity,
                    report.best_ind
                );
            }
            assert!(
                report.best_fitness <= prev,
                "generation {} best got worse, {} -> {}",
                report.generation,
                prev,
                report.best_fitness
            );
            prev = report.best_fitness;
            if report.done {
                break;
            }
        }
    }
}
