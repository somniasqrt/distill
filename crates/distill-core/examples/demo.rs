use distill_core::dataset::Dataset;

fn main() {
    let ds = Dataset::new(
        &["x", "y"],
        vec![vec![1.2, 1.15], vec![2.0, 2.0]],
        "z",
        vec![2.5, 4.0],
    )
    .unwrap();
    println!("{ds}")
}
