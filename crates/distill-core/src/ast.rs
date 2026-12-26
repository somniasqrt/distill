use std::ops::Range;

use rand::{Rng, RngExt, rngs::StdRng};

pub type NodePtr = Box<Node>;

pub const DEFAULT_OPERATOR_PROB: f64 = 0.7;
pub const DEFAULT_BINARY_PROB: f64 = 0.7;
pub const DEFAULT_VAR_PROB: f64 = 0.5;

#[derive(Clone, Copy, Debug)]
pub enum TreeGenMethod {
    Grow,
    Full,
}

pub struct TreeGenerator {
    ops: OperatorSet,
    const_range: Range<f64>,
    vars_len: usize,
    pub(crate) operator_prob: f64,
    pub(crate) binary_prob: f64,
    pub(crate) var_prob: f64,
}

impl TreeGenerator {
    pub fn new(ops: OperatorSet, const_range: Range<f64>, vars_len: usize) -> Self {
        Self {
            ops,
            const_range,
            vars_len,
            operator_prob: DEFAULT_OPERATOR_PROB,
            binary_prob: DEFAULT_BINARY_PROB,
            var_prob: DEFAULT_VAR_PROB,
        }
    }

    pub fn generate(&self, rng: &mut StdRng, method: TreeGenMethod, max_depth: usize) -> Node {
        self.subtree(rng, method, 1, max_depth)
    }

    fn subtree(
        &self,
        rng: &mut StdRng,
        method: TreeGenMethod,
        depth: usize,
        max_depth: usize,
    ) -> Node {
        if depth >= max_depth {
            return self.terminal(rng);
        }
        match method {
            TreeGenMethod::Full => self.operator(rng, method, depth, max_depth),
            TreeGenMethod::Grow => {
                // the root is always an operator, deeper nodes only with operator_prob
                if depth == 1 || rng.random_bool(self.operator_prob) {
                    self.operator(rng, method, depth, max_depth)
                } else {
                    self.terminal(rng)
                }
            }
        }
    }

    fn operator(
        &self,
        rng: &mut StdRng,
        method: TreeGenMethod,
        depth: usize,
        max_depth: usize,
    ) -> Node {
        let binary = if self.ops.unary.is_empty() {
            true
        } else if self.ops.binary.is_empty() {
            false
        } else {
            rng.random_bool(self.binary_prob)
        };
        if binary {
            let op = self.ops.binary[rng.random_range(0..self.ops.binary.len())];
            Node::binary(
                op,
                self.subtree(rng, method, depth + 1, max_depth),
                self.subtree(rng, method, depth + 1, max_depth),
            )
        } else {
            let op = self.ops.unary[rng.random_range(0..self.ops.unary.len())];
            Node::unary(op, self.subtree(rng, method, depth + 1, max_depth))
        }
    }

    fn terminal(&self, rng: &mut StdRng) -> Node {
        if rng.random_bool(self.var_prob) {
            Node::Var(rng.random_range(0..self.vars_len))
        } else {
            Node::Const(rng.random_range(self.const_range.clone()))
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Var(usize),
    Const(f64),
    Unary(UnaryOp, NodePtr),
    Binary(BinaryOp, NodePtr, NodePtr),
}

impl Node {
    pub fn evaluate(&self, vars: &[f64]) -> f64 {
        match self {
            Node::Var(idx) => vars[*idx],
            Node::Const(val) => *val,
            Node::Unary(op, node) => op.evaluate(node.evaluate(vars)),
            Node::Binary(op, node, node1) => op.evaluate(node.evaluate(vars), node1.evaluate(vars)),
        }
    }

    pub fn count(&self) -> usize {
        self.iter().count()
    }

    pub fn depth(&self) -> usize {
        match self {
            Self::Var(_) | Self::Const(_) => 1,
            Node::Unary(_, node) => node.depth() + 1,
            Node::Binary(_, left, right) => left.depth().max(right.depth()) + 1,
        }
    }

    pub fn replace_subtree(&mut self, target_index: usize, new_subtree: Node) {
        let found = self.replace_subtree_rec(&mut 0, target_index, &mut Some(new_subtree));
        assert!(found, "index out of bounds");
    }

    fn replace_subtree_rec(
        &mut self,
        current_index: &mut usize,
        target_index: usize,
        new_subtree: &mut Option<Node>,
    ) -> bool {
        if *current_index == target_index {
            *self = new_subtree.take().expect("already taken");
            true
        } else {
            *current_index += 1;
            match self {
                Node::Var(_) | Node::Const(_) => false,
                Node::Unary(_, node) => {
                    node.replace_subtree_rec(current_index, target_index, new_subtree)
                }
                Node::Binary(_, left, right) => {
                    left.replace_subtree_rec(current_index, target_index, new_subtree)
                        || right.replace_subtree_rec(current_index, target_index, new_subtree)
                }
            }
        }
    }

    pub fn get_subtree(&self, target_index: usize) -> &Node {
        self.iter().nth(target_index).expect("index out of bound")
    }

    pub fn get_subtree_mut(&mut self, target_index: usize) -> &mut Node {
        self.get_subtree_mut_rec(&mut 0, target_index)
            .expect("index out of bounds")
    }

    fn get_subtree_mut_rec(
        &mut self,
        current_index: &mut usize,
        target_index: usize,
    ) -> Option<&mut Node> {
        if *current_index == target_index {
            Some(self)
        } else {
            *current_index += 1;
            match self {
                Node::Var(_) | Node::Const(_) => None,
                Node::Unary(_, node) => node.get_subtree_mut_rec(current_index, target_index),
                Node::Binary(_, left, right) => left
                    .get_subtree_mut_rec(current_index, target_index)
                    .or_else(|| right.get_subtree_mut_rec(current_index, target_index)),
            }
        }
    }

    pub fn unary(op: UnaryOp, node: Node) -> Node {
        Node::Unary(op, Box::new(node))
    }
    pub fn binary(op: BinaryOp, node: Node, node1: Node) -> Node {
        Node::Binary(op, Box::new(node), Box::new(node1))
    }

    pub fn constants(&self) -> Vec<f64> {
        self.iter().filter_map(|i| if let Node::Const(c) = i {Some(*c)} else {None}).collect()
    }

    pub fn set_constants(&mut self, values: &[f64]) {
        self.write_constants(&mut values.iter().copied())
    }

    fn write_constants(&mut self, values: &mut impl Iterator<Item = f64>) {
        match self {
            Node::Var(_) => {}
            Node::Const(c) => *c = values.next().expect("same number of constants"),
            Node::Unary(_, a) => a.write_constants(values),
            Node::Binary(_, a, b) => {
                a.write_constants(values);
                b.write_constants(values); 
            }
        }
    }
}

impl std::fmt::Display for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Node::Var(idx) => write!(f, "v{}", idx),
            Node::Const(val) => write!(f, "{:.4}", val),
            Node::Unary(op, node) => match op {
                UnaryOp::Abs => write!(f, "|{}|", node),
                _ => write!(f, "{}({})", op.symbol(), node),
            },
            Node::Binary(op, node, node1) => write!(f, "({} {} {})", node, op.symbol(), node1),
        }
    }
}

pub struct NodeIter<'a> {
    stack: Vec<&'a Node>
}

impl<'a> Iterator for NodeIter<'a> {
    type Item = &'a Node;

    fn next(&mut self) -> Option<Self::Item> {
        let popped = self.stack.pop()?;
        match popped {
            Node::Var(_) | Node::Const(_) => {},
            Node::Unary(_, node) => self.stack.push(node),
            Node::Binary(_, node, node1) => {self.stack.push(node1); self.stack.push(node) },
        }
        Some(popped)
    }
}

impl Node {
    pub fn iter(&self) -> NodeIter<'_> {
        NodeIter { stack: vec![self] }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sin,
    Cos,
    Tan,
    Cot,
    Exp,
    Ln,
}

impl UnaryOp {
    pub const ALL: [UnaryOp; 8] = [
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tan,
        UnaryOp::Cot,
        UnaryOp::Exp,
        UnaryOp::Ln,
    ];

    pub fn evaluate(self, val: f64) -> f64 {
        match self {
            Self::Neg => -val,
            Self::Abs => val.abs(),
            Self::Sin => val.sin(),
            Self::Cos => val.cos(),
            Self::Tan => val.tan().clamp(-1e12, 1e12),
            Self::Cot => {
                let t = val.tan();
                if t.abs() > 1e-6 {
                    1.0 / t
                } else {
                    1.0 / (t.signum() * 1e-6)
                }
            }
            Self::Ln => {
                if val.abs() > 1e-9 {
                    val.abs().ln()
                } else {
                    0.0
                }
            }
            Self::Exp => val.clamp(-50.0, 50.0).exp(),
        }
    }
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Neg => "-",
            Self::Abs => "",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Cot => "cot",
            Self::Exp => "exp",
            Self::Ln => "ln",
        }
    }

    pub fn random(rng: &mut impl Rng) -> Self {
        Self::ALL[rng.random_range(0..Self::ALL.len())]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 5] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
    ];

    pub fn evaluate(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Add => left + right,
            Self::Sub => left - right,
            Self::Mul => left * right,
            Self::Div => {
                if right.abs() > 1e-6 {
                    left / right
                } else {
                    left / (right.signum() * 1e-6)
                }
            }
            Self::Pow => {
                let r = left.powf(right);
                let r = if r.is_nan() {
                    left.abs().powf(right)
                } else {
                    r
                };
                r.clamp(-1e12, 1e12)
            }
        }
    }

    pub fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Pow => "^",
        }
    }

    pub fn random(rng: &mut impl Rng) -> Self {
        Self::ALL[rng.random_range(0..Self::ALL.len())]
    }
}

#[derive(Clone, Debug)]
pub struct OperatorSet {
    pub(crate) unary: Vec<UnaryOp>,
    pub(crate) binary: Vec<BinaryOp>,
}

impl OperatorSet {
    pub fn new(unary: Vec<UnaryOp>, binary: Vec<BinaryOp>) -> Self {
        Self { unary, binary }
    }

    pub fn all() -> Self {
        OperatorSet::new(UnaryOp::ALL.into(), BinaryOp::ALL.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Node::{Const, Var};
    use rand::SeedableRng;

    #[test]
    fn test_node_display() {
        let equation = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Pow, Const(2.0), Var(0)),
            Var(0),
        );

        let expected = String::from("((2.0000 ^ v0) + v0)");
        let result = format!("{}", equation);

        assert_eq!(
            result, expected,
            "node display failed for ((2.0000 ^ v0) + v0)"
        )
    }

    #[test]
    fn test_evaluate() {
        // 2^x + x
        let equation = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Pow, Const(2.0), Var(0)),
            Var(0),
        );

        let x = 3.0;
        let expected = 11.0;
        let result = equation.evaluate(&[x]);

        assert_eq!(result, expected, "evaluation of 2^v0 + x failed for v0=3.0");
    }

    fn test_generator() -> (TreeGenerator, StdRng) {
        let ops = OperatorSet::new(UnaryOp::ALL.to_vec(), BinaryOp::ALL.to_vec());
        let generator = TreeGenerator::new(ops, -10.0..10.0, 2);
        (generator, StdRng::seed_from_u64(42))
    }

    #[test]
    fn test_generate_full_tree() {
        let (generator, mut rng) = test_generator();
        for max_depth in 1..=6 {
            for _ in 0..50 {
                let tree = generator.generate(&mut rng, TreeGenMethod::Full, max_depth);
                assert_eq!(tree.depth(), max_depth, "max_depth={max_depth}: {tree}");
            }
        }
    }

    #[test]
    fn test_generate_grow_tree() {
        let (generator, mut rng) = test_generator();
        for max_depth in 1..=6 {
            for _ in 0..50 {
                let tree = generator.generate(&mut rng, TreeGenMethod::Grow, max_depth);
                let min_depth = max_depth.min(2);
                assert!(
                    (min_depth..=max_depth).contains(&tree.depth()),
                    "max_depth={max_depth}: {tree}"
                );
            }
        }
    }

    #[test]
    fn test_generate_one_sided_operator_set() {
        // only binary or only unary operators must not panic on the empty set
        let mut rng = StdRng::seed_from_u64(7);
        for ops in [
            OperatorSet::new(vec![], BinaryOp::ALL.to_vec()),
            OperatorSet::new(UnaryOp::ALL.to_vec(), vec![]),
        ] {
            let generator = TreeGenerator::new(ops, -1.0..1.0, 1);
            for _ in 0..50 {
                generator.generate(&mut rng, TreeGenMethod::Full, 4);
            }
        }
    }

    #[test]
    fn test_generate_respects_var_prob() {
        // var_prob = 1.0 means every leaf is a variable
        let (mut generator, mut rng) = test_generator();
        generator.var_prob = 1.0;
        let tree = generator.generate(&mut rng, TreeGenMethod::Full, 1);
        assert!(matches!(tree, Node::Var(_)), "{tree}");
    }

    #[test]
    fn test_protected_ops() {
        assert!(BinaryOp::Div.evaluate(1.0, 0.0).is_finite());
        assert_eq!(BinaryOp::Pow.evaluate(0.0, 0.0), 1.0);
        assert_eq!(BinaryOp::Pow.evaluate(-2.0, 2.0), 4.0);
        assert_eq!(BinaryOp::Pow.evaluate(-4.0, 0.5), 2.0);
        assert_eq!(BinaryOp::Pow.evaluate(0.0, -1.0), 1e12);
        assert_eq!(BinaryOp::Pow.evaluate(10.0, 400.0), 1e12);
        assert!(UnaryOp::Cot.evaluate(0.0).is_finite());
        assert_eq!(UnaryOp::Ln.evaluate(0.0), 0.0);
        assert!(UnaryOp::Exp.evaluate(1e6).is_finite());
    }

    #[test]
    fn test_count() {
        let tree = Node::unary(
            UnaryOp::Sin,
            Node::binary(BinaryOp::Add, Node::Var(0), Node::Const(2.0)),
        );
        assert_eq!(tree.count(), 4);
    }

    #[test]
    fn test_depth() {
        let tree = Node::unary(
            UnaryOp::Sin,
            Node::binary(BinaryOp::Add, Node::Var(0), Node::Const(2.0)),
        );
        assert_eq!(tree.depth(), 3);
    }

    #[test]
    fn test_get_subtree() {
        // 2^x + x
        let tree = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Pow, Node::Const(2.0), Node::Var(0)),
            Node::Var(0),
        );
        assert_eq!(format!("{}", tree.get_subtree(0)), "((2.0000 ^ v0) + v0)");
        assert_eq!(format!("{}", tree.get_subtree(1)), "(2.0000 ^ v0)");
        assert_eq!(format!("{}", tree.get_subtree(2)), "2.0000");
    }

    #[test]
    fn test_iter_matches_get_subtree() {
        let tree = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Mul, Node::Const(2.0), Node::Var(0)),
            Node::unary(UnaryOp::Sin, Node::Const(1.0)),
        );
        assert_eq!(tree.iter().count(), tree.count());
        for (i, node) in tree.iter().enumerate() {
            assert!(std::ptr::eq(node, tree.get_subtree(i)), "index {i}: {node}");
        }
    }

    #[test]
    fn test_iter_preorder() {
        let tree = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Mul, Node::Const(2.0), Node::Var(0)),
            Node::unary(UnaryOp::Sin, Node::Const(1.0)),
        );
        let order: Vec<String> = tree.iter().map(|n| n.to_string()).collect();
        assert_eq!(
            order,
            [
                "((2.0000 * v0) + sin(1.0000))",
                "(2.0000 * v0)",
                "2.0000",
                "v0",
                "sin(1.0000)",
                "1.0000",
            ]
        );
    }

    #[test]
    fn test_iter_single_leaf() {
        let leaf = Node::Var(0);
        let nodes: Vec<&Node> = leaf.iter().collect();
        assert_eq!(nodes.len(), 1);
        assert!(std::ptr::eq(nodes[0], &leaf));
    }

    #[test]
    fn test_get_subtree_mut() {
        // 2^x + x
        let mut tree = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Pow, Node::Const(2.0), Node::Var(0)),
            Node::Var(0),
        );
        if let Node::Binary(op, _, _) = tree.get_subtree_mut(0) {
            *op = BinaryOp::Mul;
        }
        assert_eq!(format!("{}", tree), "((2.0000 ^ v0) * v0)");
        if let Node::Const(val) = tree.get_subtree_mut(2) {
            *val = 7.5;
        }
        assert_eq!(format!("{}", tree), "((7.5000 ^ v0) * v0)");
    }

    #[test]
    fn test_replace_subtree() {
        // 2^x + x
        let mut tree = Node::binary(
            BinaryOp::Add,
            Node::binary(BinaryOp::Pow, Node::Const(2.0), Node::Var(0)),
            Node::Var(0),
        );
        tree.replace_subtree(2, Node::Const(5.0));
        assert_eq!(format!("{}", tree), "((5.0000 ^ v0) + v0)");
        tree.replace_subtree(1, Node::unary(UnaryOp::Sin, Node::Var(0)));
        assert_eq!(format!("{}", tree), "(sin(v0) + v0)");
        tree.replace_subtree(0, Node::Var(0));
        assert_eq!(format!("{}", tree), "v0");
    }
}
