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
        let node = simplify(node);
        let complexity = node.count();
        Self {
            node,
            fitness: f64::INFINITY,
            complexity,
        }
    }
    pub fn evaluate_fitness(&mut self, dataset: &Dataset, fit: &Fitness) {
        self.fitness = fitness_of(&self.node, dataset, fit);
    }
}

fn fitness_of(node: &Node, dataset: &Dataset, fit: &Fitness) -> f64 {
    let n = dataset.outputs.len() as f64;
    let errs = dataset
        .inputs
        .iter()
        .zip(dataset.outputs.iter())
        .map(|(i, o)| node.evaluate(i) - o)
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
    if score.is_finite() {
        score
    } else {
        f64::INFINITY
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

    pub fn seed(&self) -> u64 {
        self.config.seed.expect("seed is set in Engine::new")
    }

    pub fn step(&mut self) -> Report {
        self.evaluate_population();
        self.optimize_population();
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

    fn optimize_population(&mut self) {
        let steps = self.config.const_opt_steps;
        if steps == 0 {
            return;
        }
        let dataset = &self.dataset;
        let fit = &self.config.fitness;
        self.population.par_iter_mut().for_each(|ind| {
            ind.fitness = optimize_constants(&mut ind.node, dataset, fit, steps);
        });
    }

    fn next_population(&mut self) {
        self.population.sort_by(compare);
        let n = self.population.len();
        let e = self.config.elite_count();
        let k = self.config.tournament_size;
        let n_vars = self.dataset.vars_count();
        let mut keep: Vec<usize> = (0..e).collect();
        keep.extend(
            front_indices(&self.population)
                .into_iter()
                .filter(|&i| i >= e),
        );
        let mut next: Vec<Individual> = keep.iter().map(|&i| self.population[i].clone()).collect();
        let e = next.len().min(n);
        next.truncate(e);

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
        let front: Vec<Model> = front_indices(&self.population)
            .into_iter()
            .map(|i| {
                let ind = &self.population[i];
                Model {
                    node: ind.node.clone(),
                    fitness: ind.fitness,
                    complexity: ind.complexity,
                }
            })
            .collect();
        let points: Vec<(usize, f64)> = front.iter().map(|m| (m.complexity, m.fitness)).collect();
        let skip_first = matches!(front.first().map(|m| &m.node), Some(Node::Const(_)));
        let knee = knee_index(&points, skip_first);
        let front_mean_fitness = if front.is_empty() {
            f64::INFINITY
        } else {
            front.iter().map(|m| m.fitness).sum::<f64>() / front.len() as f64
        };
        Report {
            generation,
            done,
            best_fitness,
            mean_fitness,
            best_complexity,
            best_ind,
            front,
            knee,
            front_mean_fitness,
        }
    }

    fn is_done(&self) -> bool {
        self.config
            .max_generations
            .is_some_and(|m| self.generation >= m)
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
    pub front: Vec<Model>,
    pub knee: usize,
    pub front_mean_fitness: f64,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub node: Node,
    pub fitness: f64,
    pub complexity: usize,
}

fn front_indices(population: &[Individual]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..population.len())
        .filter(|&i| population[i].fitness.is_finite())
        .collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (&population[a], &population[b]);
        a.complexity
            .cmp(&b.complexity)
            .then(a.fitness.total_cmp(&b.fitness))
    });

    let mut best = f64::INFINITY;
    let mut front = Vec::new();
    for i in order {
        if population[i].fitness < best * (1.0 - 1e-6) {
            best = population[i].fitness;
            front.push(i);
        }
    }
    front
}

fn knee_index(front: &[(usize, f64)], skip_first: bool) -> usize {
    let mut best = front.len().saturating_sub(1);
    let mut best_score = f64::NEG_INFINITY;
    for i in 1..front.len() {
        if i == 1 && skip_first {
            continue;
        }
        let (prev_complexity, prev_fitness) = front[i - 1];
        let (complexity, fitness) = front[i];
        let gain = prev_fitness.max(f64::MIN_POSITIVE).ln() - fitness.max(f64::MIN_POSITIVE).ln();
        let score = gain / (complexity - prev_complexity) as f64;
        if score > best_score {
            best_score = score;
            best = i;
        }
    }
    best
}

fn collect_constants(node: &Node, out: &mut Vec<f64>) {
    match node {
        Node::Var(_) => {}
        Node::Const(c) => out.push(*c),
        Node::Unary(_, a) => collect_constants(a, out),
        Node::Binary(_, a, b) => {
            collect_constants(a, out);
            collect_constants(b, out);
        }
    }
}

fn write_constants(node: &mut Node, values: &mut impl Iterator<Item = f64>) {
    match node {
        Node::Var(_) => {}
        Node::Const(c) => *c = values.next().expect("same number of constants"),
        Node::Unary(_, a) => write_constants(a, values),
        Node::Binary(_, a, b) => {
            write_constants(a, values);
            write_constants(b, values);
        }
    }
}

fn optimize_constants(node: &mut Node, dataset: &Dataset, fit: &Fitness, steps: usize) -> f64 {
    let mut c = Vec::new();
    collect_constants(node, &mut c);
    let mut work = node.clone();
    let mut loss_at = |values: &[f64]| {
        write_constants(&mut work, &mut values.iter().copied());
        fitness_of(&work, dataset, fit)
    };

    let mut loss = loss_at(&c);
    if c.is_empty() || !loss.is_finite() {
        return loss;
    }

    let mut step = 1.0;
    for _ in 0..steps {
        let grad: Vec<f64> = (0..c.len())
            .map(|j| {
                let h = 1e-6 * (1.0 + c[j].abs());
                let mut shifted = c.clone();
                shifted[j] += h;
                (loss_at(&shifted) - loss) / h
            })
            .collect();
        let norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            break;
        }

        let mut improved = false;
        for _ in 0..20 {
            let trial: Vec<f64> = c
                .iter()
                .zip(&grad)
                .map(|(ci, gi)| ci - step * gi / norm)
                .collect();
            let trial_loss = loss_at(&trial);
            if trial_loss < loss {
                c = trial;
                loss = trial_loss;
                step *= 1.5;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }

    write_constants(node, &mut c.into_iter());
    loss
}

fn simplify(node: Node) -> Node {
    match node {
        Node::Var(_) | Node::Const(_) => node,
        Node::Unary(op, a) => {
            let a = simplify(*a);
            if let Node::Const(c) = a {
                return Node::Const(op.evaluate(c));
            }
            if op == UnaryOp::Neg
                && let Node::Unary(UnaryOp::Neg, inner) = a
            {
                return *inner;
            }
            Node::unary(op, a)
        }
        Node::Binary(op, a, b) => {
            let a = simplify(*a);
            let b = simplify(*b);
            if let (Node::Const(x), Node::Const(y)) = (&a, &b) {
                return Node::Const(op.evaluate(*x, *y));
            }
            match op {
                BinaryOp::Add if is(&a, 0.0) => b,
                BinaryOp::Add if is(&b, 0.0) => a,
                BinaryOp::Sub if is(&b, 0.0) => a,
                BinaryOp::Sub if a == b => Node::Const(0.0),
                BinaryOp::Mul if is(&a, 0.0) || is(&b, 0.0) => Node::Const(0.0),
                BinaryOp::Mul if is(&a, 1.0) => b,
                BinaryOp::Mul if is(&b, 1.0) => a,
                BinaryOp::Div if is(&b, 1.0) => a,
                BinaryOp::Div if is(&a, 0.0) => Node::Const(0.0),
                BinaryOp::Div if a == b => Node::Const(1.0),
                BinaryOp::Pow if is(&b, 1.0) => a,
                BinaryOp::Pow if is(&b, 0.0) => Node::Const(1.0),
                _ => Node::binary(op, a, b),
            }
        }
    }
}

fn is(node: &Node, value: f64) -> bool {
    matches!(node, Node::Const(c) if *c == value)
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
    fn test_report_front() {
        let mut engine = Engine::new(
            Config {
                population_size: 100,
                seed: Some(7),
                ..Default::default()
            },
            linear_dataset(),
        )
        .unwrap();
        let report = engine.step();
        let front = &report.front;
        assert!(!front.is_empty());
        assert!(report.knee < front.len());
        assert_eq!(front.last().unwrap().fitness, report.best_fitness);
        for pair in front.windows(2) {
            assert!(pair[0].complexity < pair[1].complexity);
            assert!(pair[0].fitness > pair[1].fitness);
        }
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
            if report.generation.is_multiple_of(5) || report.done {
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

#[cfg(test)]
mod pareto_tests {
    use super::*;

    fn ind(node: Node, fitness: f64) -> Individual {
        let mut i = Individual::new(node);
        i.fitness = fitness;
        i
    }

    #[test]
    fn test_front_keeps_only_non_dominated() {
        let x = || Node::Var(0);
        let pop = vec![
            ind(x(), 5.0),
            ind(Node::Const(1.0), 7.0),
            ind(Node::binary(BinaryOp::Mul, x(), x()), 1.0),
            ind(Node::binary(BinaryOp::Add, x(), x()), 6.0),
            ind(
                Node::binary(BinaryOp::Mul, x(), Node::binary(BinaryOp::Add, x(), x())),
                2.0,
            ),
            ind(
                Node::binary(BinaryOp::Mul, x(), Node::binary(BinaryOp::Mul, x(), x())),
                0.5,
            ), // 5
        ];
        assert_eq!(front_indices(&pop), vec![0, 2, 5]);
    }

    #[test]
    fn test_knee_skips_step_from_constant() {
        let front = [(1, 100.0), (3, 1.0), (9, 0.1), (31, 0.02)];
        assert_eq!(knee_index(&front, true), 2);
    }

    #[test]
    fn test_knee_keeps_step_from_variable() {
        let front = [(1, 0.04), (2, 1e-13), (4, 0.99e-13)];
        assert_eq!(knee_index(&front, false), 1);
    }

    #[test]
    fn test_knee_prefers_big_jump() {
        // error falls 100x from 3 to 5 nodes, then barely moves
        let front = [(1, 10.0), (3, 5.0), (5, 0.05), (9, 0.04), (15, 0.039)];
        assert_eq!(knee_index(&front, true), 2);
    }
}

#[cfg(test)]
mod optimize_tests {
    use super::*;

    #[test]
    fn test_finds_constants_of_parabola() {
        // y = 2x^2 + 3, tree c1 * x * x + c2 starting from c1 = 1, c2 = 0
        let xs: Vec<f64> = (0..21).map(|i| -2.0 + 0.2 * i as f64).collect();
        let dataset = Dataset::new(
            &["x"],
            xs.iter().map(|&x| vec![x]).collect(),
            "y",
            xs.iter().map(|&x| 2.0 * x * x + 3.0).collect(),
        )
        .unwrap();
        let x = || Node::Var(0);
        let mut tree = Node::binary(
            BinaryOp::Add,
            Node::binary(
                BinaryOp::Mul,
                Node::Const(1.0),
                Node::binary(BinaryOp::Mul, x(), x()),
            ),
            Node::Const(0.0),
        );
        let before = fitness_of(&tree, &dataset, &Fitness::Mse);
        let after = optimize_constants(&mut tree, &dataset, &Fitness::Mse, 200);
        assert!(after < before * 1e-6, "{before} -> {after}");

        let mut c = Vec::new();
        collect_constants(&tree, &mut c);
        assert!(
            (c[0] - 2.0).abs() < 1e-3 && (c[1] - 3.0).abs() < 1e-3,
            "{c:?}"
        );
    }
}

#[cfg(test)]
mod simplify_tests {
    use super::*;

    fn x() -> Node {
        Node::Var(0)
    }
    fn c(v: f64) -> Node {
        Node::Const(v)
    }
    fn bin(op: BinaryOp, a: Node, b: Node) -> Node {
        Node::binary(op, a, b)
    }

    #[test]
    fn test_folds_constant_subtrees() {
        // x * (-6.5 + 3.5) -> x * -3
        let tree = bin(BinaryOp::Mul, x(), bin(BinaryOp::Add, c(-6.5), c(3.5)));
        assert_eq!(simplify(tree), bin(BinaryOp::Mul, x(), c(-3.0)));
        // sin(0) + x -> x
        let tree = bin(BinaryOp::Add, Node::unary(UnaryOp::Sin, c(0.0)), x());
        assert_eq!(simplify(tree), x());
    }

    #[test]
    fn test_identities() {
        assert_eq!(simplify(bin(BinaryOp::Mul, c(1.0), x())), x());
        assert_eq!(simplify(bin(BinaryOp::Add, x(), c(0.0))), x());
        assert_eq!(simplify(bin(BinaryOp::Sub, x(), x())), c(0.0));
        assert_eq!(simplify(bin(BinaryOp::Div, x(), x())), c(1.0));
        assert_eq!(simplify(bin(BinaryOp::Mul, x(), c(0.0))), c(0.0));
        assert_eq!(simplify(bin(BinaryOp::Pow, x(), c(1.0))), x());
        let neg = |n| Node::unary(UnaryOp::Neg, n);
        assert_eq!(simplify(neg(neg(x()))), x());
    }

    #[test]
    fn test_cascades_bottom_up() {
        // (x - x) * y + 1 * x  ->  0 * y + x  ->  0 + x  ->  x
        let tree = bin(
            BinaryOp::Add,
            bin(BinaryOp::Mul, bin(BinaryOp::Sub, x(), x()), Node::Var(1)),
            bin(BinaryOp::Mul, c(1.0), x()),
        );
        assert_eq!(simplify(tree), x());
    }
}
