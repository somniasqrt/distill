use std::time::Instant;

use distill_core::config::Config;
use distill_core::dataset::Dataset;
use distill_core::engine::Engine;

fn main() {
    let mut args = std::env::args().skip(1);
    let steps: usize = args
        .next()
        .map_or(5, |s| s.parse().expect("const_opt_steps"));
    let gens: usize = args.next().map_or(50, |s| s.parse().expect("generations"));

    let n = 200;
    let inputs: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            vec![-std::f64::consts::PI + 2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64]
        })
        .collect();
    let outputs: Vec<f64> = inputs.iter().map(|row| row[0].sin()).collect();
    let dataset = Dataset::new(&["x"], inputs, "y", outputs).expect("valid dataset");

    let config = Config {
        seed: Some(1),
        const_opt_steps: steps,
        target_fitness: 0.0,
        max_generations: None,
        ..Default::default()
    };
    let mut engine = Engine::new(config, dataset).expect("valid config");

    let start = Instant::now();
    let mut report = engine.step();
    for _ in 1..gens {
        report = engine.step();
    }
    let elapsed = start.elapsed().as_secs_f64();

    println!(
        "const_opt_steps={steps} generations={gens} total={elapsed:.2}s per_generation={:.1}ms best={:.3e} complexity={}",
        elapsed * 1000.0 / gens as f64,
        report.best_fitness,
        report.best_complexity
    );
}
