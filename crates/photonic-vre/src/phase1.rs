// Phase 1: Semantic Layer - AST Types for Rust VRE

use std::collections::{HashMap, HashSet};
use std::fmt;
use crate::tokenize::TokenizeResult;

// =============================================================================
// AST Types
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeType {
    Proposition,
    Variable,
    Function,
    Connective,
    Quantifier,
    Conditional,
    Literal,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectiveType {
    Not,
    And,
    Or,
    Implies,
    Iff,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantifierType {
    Forall,
    Exists,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ASTNode {
    Proposition { name: String, args: Vec<ASTNode> },
    Variable { name: String },
    Function { name: String, args: Vec<ASTNode> },
    Connective { op: ConnectiveType, left: Option<Box<ASTNode>>, right: Option<Box<ASTNode>> },
    Quantifier { quant_type: QuantifierType, var: String, body: Box<ASTNode> },
    Conditional { condition: Box<ASTNode>, then_branch: Box<ASTNode>, else_branch: Box<ASTNode> },
    Literal { value: LiteralValue },
}

#[derive(Debug, Clone, PartialEq)]
pub enum LiteralValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Unit,
}

impl fmt::Display for ASTNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ASTNode::Proposition { name, args } => {
                if args.is_empty() {
                    write!(f, "{}", name)
                } else {
                    let args_str: Vec<String> = args.iter().map(|a| a.to_string()).collect();
                    write!(f, "{}({})", name, args_str.join(", "))
                }
            }
            ASTNode::Variable { name } => write!(f, "{}", name),
            ASTNode::Function { name, args } => {
                let args_str: Vec<String> = args.iter().map(|a| a.to_string()).collect();
                write!(f, "{}({})", name, args_str.join(", "))
            }
            ASTNode::Connective { op, left, right } => {
                match op {
                    ConnectiveType::Not => write!(f, "¬{}", right.as_ref().unwrap()),
                    ConnectiveType::And => write!(f, "({} ∧ {})", left.as_ref().unwrap(), right.as_ref().unwrap()),
                    ConnectiveType::Or => write!(f, "({} ∨ {})", left.as_ref().unwrap(), right.as_ref().unwrap()),
                    ConnectiveType::Implies => write!(f, "({} → {})", left.as_ref().unwrap(), right.as_ref().unwrap()),
                    ConnectiveType::Iff => write!(f, "({} ↔ {})", left.as_ref().unwrap(), right.as_ref().unwrap()),
                }
            }
            ASTNode::Quantifier { quant_type, var, body } => {
                let sym = match quant_type {
                    QuantifierType::Forall => "∀",
                    QuantifierType::Exists => "∃",
                };
                write!(f, "{}{}.{}", sym, var, body)
            }
            ASTNode::Conditional { condition, then_branch, else_branch } => {
                write!(f, "(if {} then {} else {})", condition, then_branch, else_branch)
            }
            ASTNode::Literal { value } => write!(f, "{}", value),
        }
    }
}

impl fmt::Display for LiteralValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiteralValue::Bool(b) => write!(f, "{}", b),
            LiteralValue::Int(i) => write!(f, "{}", i),
            LiteralValue::Float(fl) => write!(f, "{}", fl),
            LiteralValue::String(s) => write!(f, "{}", s),
            LiteralValue::Unit => write!(f, "()"),
        }
    }
}

impl ASTNode {
    pub fn node_type(&self) -> NodeType {
        match self {
            ASTNode::Proposition { .. } => NodeType::Proposition,
            ASTNode::Variable { .. } => NodeType::Variable,
            ASTNode::Function { .. } => NodeType::Function,
            ASTNode::Connective { .. } => NodeType::Connective,
            ASTNode::Quantifier { .. } => NodeType::Quantifier,
            ASTNode::Conditional { .. } => NodeType::Conditional,
            ASTNode::Literal { .. } => NodeType::Literal,
        }
    }

    pub fn variables(&self) -> Vec<String> {
        let mut vars = HashSet::new();
        self.collect_vars(&mut vars);
        vars.into_iter().collect()
    }

    fn collect_vars(&self, vars: &mut HashSet<String>) {
        match self {
            ASTNode::Proposition { args, .. } | ASTNode::Function { args, .. } => {
                for arg in args {
                    arg.collect_vars(vars);
                }
            }
            ASTNode::Variable { name } => { vars.insert(name.clone()); }
            ASTNode::Connective { left, right, .. } => {
                if let Some(l) = left { l.collect_vars(vars); }
                if let Some(r) = right { r.collect_vars(vars); }
            }
            ASTNode::Quantifier { var, body, .. } => {
                body.collect_vars(vars);
                vars.remove(var);
            }
            ASTNode::Conditional { condition, then_branch, else_branch } => {
                condition.collect_vars(vars);
                then_branch.collect_vars(vars);
                else_branch.collect_vars(vars);
            }
            ASTNode::Literal { .. } => {}
        }
    }
}

// =============================================================================
// Environment
// =============================================================================

#[derive(Debug, Clone)]
pub struct Environment {
    bindings: HashMap<String, LiteralValue>,
    parent: Option<Box<Environment>>,
}

impl Environment {
    pub fn new() -> Self {
        Self { bindings: HashMap::new(), parent: None }
    }

    pub fn with_parent(parent: Environment) -> Self {
        Self { bindings: HashMap::new(), parent: Some(Box::new(parent)) }
    }

    pub fn get(&self, name: &str) -> Option<&LiteralValue> {
        self.bindings.get(name).or_else(|| self.parent.as_ref().and_then(|p| p.get(name)))
    }

    pub fn set(&mut self, name: String, value: LiteralValue) {
        self.bindings.insert(name, value);
    }

    pub fn copy(&self) -> Self {
        Self {
            bindings: self.bindings.clone(),
            parent: self.parent.clone(),
        }
    }

    pub fn with_var(&self, name: String, value: LiteralValue) -> Self {
        let mut new = self.copy();
        new.bindings.insert(name, value);
        new
    }
}

impl Default for Environment {
    fn default() -> Self { Self::new() }
}

// =============================================================================
// Parser
// =============================================================================

pub struct Parser {
    text: String,
    tokens: Vec<u32>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<u32>, text: String) -> Self {
        Self { text, tokens, pos: 0 }
    }

    pub fn parse(&mut self) -> ASTNode {
        if self.text.trim().is_empty() {
            return ASTNode::Literal { value: LiteralValue::Unit };
        }

        let words = self.split_words(&self.text);
        if words.is_empty() {
            return ASTNode::Literal { value: LiteralValue::Unit };
        }
        if words.len() == 1 {
            return ASTNode::Proposition { name: words[0].clone(), args: vec![] };
        }

        let mut props = words.into_iter().map(|w| ASTNode::Proposition { name: w, args: vec![] }).collect::<Vec<_>>();
        let mut result = props.remove(0);
        for p in props {
            result = ASTNode::Connective { op: ConnectiveType::And, left: Some(Box::new(result)), right: Some(Box::new(p)) };
        }
        result
    }

    fn split_words(&self, text: &str) -> Vec<String> {
        let mut words = Vec::new();
        let mut current = String::new();
        for ch in text.chars() {
            if ch.is_whitespace() {
                if !current.is_empty() {
                    words.push(current);
                    current = String::new();
                }
            } else {
                current.push(ch);
            }
        }
        if !current.is_empty() {
            words.push(current);
        }
        words
    }
}

// =============================================================================
// Evaluator
// =============================================================================

fn to_bool(value: &LiteralValue) -> bool {
    match value {
        LiteralValue::Bool(b) => *b,
        LiteralValue::Int(i) => *i != 0,
        LiteralValue::Float(fl) => *fl != 0.0,
        LiteralValue::String(s) => !s.is_empty() && s != "false" && s != "0" && s != "False",
        LiteralValue::Unit => false,
    }
}

#[derive(Debug)]
pub struct EvalError(pub String);

pub struct Evaluator {
    env: Environment,
}

impl Evaluator {
    pub fn new() -> Self {
        Self { env: Environment::new() }
    }

    pub fn with_env(env: Environment) -> Self {
        Self { env }
    }

    pub fn eval(&self, node: &ASTNode) -> Result<LiteralValue, EvalError> {
        match node {
            ASTNode::Literal { value } => Ok(value.clone()),

            ASTNode::Variable { name } => {
                self.env.get(name).cloned().ok_or_else(|| EvalError(format!("Undefined variable: {}", name)))
            }

            ASTNode::Proposition { name, args } => {
                let _args: Result<Vec<_>, _> = args.iter().map(|a| self.eval(a)).collect();
                Ok(LiteralValue::String(node.to_string()))
            }

            ASTNode::Function { name, args } => {
                let _args: Result<Vec<_>, _> = args.iter().map(|a| self.eval(a)).collect();
                Ok(LiteralValue::String(node.to_string()))
            }

            ASTNode::Connective { op, left, right } => self.eval_connective(op.clone(), left, right),

            ASTNode::Quantifier { quant_type, var, body } => self.eval_quantifier(quant_type.clone(), var, body),

            ASTNode::Conditional { condition, then_branch, else_branch } => {
                let cond = self.eval(condition)?;
                if to_bool(&cond) {
                    self.eval(then_branch)
                } else {
                    self.eval(else_branch)
                }
            }

            ASTNode::Literal { value } => Ok(value.clone()),
        }
    }

    fn eval_connective(&self, op: ConnectiveType, left: &Option<Box<ASTNode>>, right: &Option<Box<ASTNode>>) -> Result<LiteralValue, EvalError> {
        match op {
            ConnectiveType::Not => {
                let right = self.eval(right.as_ref().unwrap())?;
                Ok(LiteralValue::Bool(!to_bool(&right)))
            }
            ConnectiveType::And => {
                let left_val = self.eval(left.as_ref().unwrap())?;
                if !to_bool(&left_val) {
                    return Ok(LiteralValue::Bool(false));
                }
                let right_val = self.eval(right.as_ref().unwrap())?;
                Ok(LiteralValue::Bool(to_bool(&right_val)))
            }
            ConnectiveType::Or => {
                let left_val = self.eval(left.as_ref().unwrap())?;
                if to_bool(&left_val) {
                    return Ok(LiteralValue::Bool(true));
                }
                let right_val = self.eval(right.as_ref().unwrap())?;
                Ok(LiteralValue::Bool(to_bool(&right_val)))
            }
            ConnectiveType::Implies => {
                let left_val = self.eval(left.as_ref().unwrap())?;
                if !to_bool(&left_val) {
                    return Ok(LiteralValue::Bool(true));
                }
                let right_val = self.eval(right.as_ref().unwrap())?;
                Ok(LiteralValue::Bool(to_bool(&right_val)))
            }
            ConnectiveType::Iff => {
                let left_val = self.eval(left.as_ref().unwrap())?;
                let right_val = self.eval(right.as_ref().unwrap())?;
                Ok(LiteralValue::Bool(to_bool(&left_val) == to_bool(&right_val)))
            }
        }
    }

    fn eval_quantifier(&self, quant_type: QuantifierType, var: &str, body: &ASTNode) -> Result<LiteralValue, EvalError> {
        let domain = vec![
            LiteralValue::Bool(true),
            LiteralValue::Bool(false),
            LiteralValue::Int(0),
            LiteralValue::Int(1),
            LiteralValue::Int(2),
            LiteralValue::String("a".to_string()),
            LiteralValue::String("b".to_string()),
            LiteralValue::String("c".to_string()),
        ];

        match quant_type {
            QuantifierType::Forall => {
                for val in domain {
                    let mut new_env = self.env.copy();
                    new_env.bindings.insert(var.to_string(), val);
                    let evaluator = Evaluator::with_env(new_env);
                    let result = evaluator.eval(body)?;
                    if !to_bool(&result) {
                        return Ok(LiteralValue::Bool(false));
                    }
                }
                Ok(LiteralValue::Bool(true))
            }
            QuantifierType::Exists => {
                for val in domain {
                    let mut new_env = self.env.copy();
                    new_env.bindings.insert(var.to_string(), val);
                    let evaluator = Evaluator::with_env(new_env);
                    let result = evaluator.eval(body)?;
                    if to_bool(&result) {
                        return Ok(LiteralValue::Bool(true));
                    }
                }
                Ok(LiteralValue::Bool(false))
            }
        }
    }
}

// =============================================================================
// Logic Transformations
// =============================================================================

pub fn negate(node: &ASTNode) -> ASTNode {
    match node {
        ASTNode::Connective { op: ConnectiveType::Not, right, .. } => {
            let inner = right.as_ref().unwrap();
            // Double negation: ¬(¬P) = P
            if let ASTNode::Connective { op: ConnectiveType::Not, right: Some(inner_right), .. } = inner.as_ref() {
                return (**inner_right).clone();
            }
            // ¬(A ∧ B) = ¬A ∨ ¬B
            if let ASTNode::Connective { op: ConnectiveType::And, left, right } = inner.as_ref() {
                return ASTNode::Connective {
                    op: ConnectiveType::Or,
                    left: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: left.clone() })),
                    right: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: right.clone() })),
                };
            }
            // ¬(A ∨ B) = ¬A ∧ ¬B
            if let ASTNode::Connective { op: ConnectiveType::Or, left, right } = inner.as_ref() {
                return ASTNode::Connective {
                    op: ConnectiveType::And,
                    left: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: left.clone() })),
                    right: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: right.clone() })),
                };
            }
            // ¬(A → B) = A ∧ ¬B
            if let ASTNode::Connective { op: ConnectiveType::Implies, left, right } = inner.as_ref() {
                return ASTNode::Connective {
                    op: ConnectiveType::And,
                    left: left.clone(),
                    right: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: right.clone() })),
                };
            }
            // ¬(A ↔ B) = (A ∧ ¬B) ∨ (¬A ∧ B)
            if let ASTNode::Connective { op: ConnectiveType::Iff, left, right } = inner.as_ref() {
                return ASTNode::Connective {
                    op: ConnectiveType::Or,
                    left: Some(Box::new(ASTNode::Connective {
                        op: ConnectiveType::And,
                        left: left.clone(),
                        right: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: right.clone() })),
                    })),
                    right: Some(Box::new(ASTNode::Connective {
                        op: ConnectiveType::And,
                        left: Some(Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: left.clone() })),
                        right: right.clone(),
                    })),
                };
            }
            // ¬(∀x.P) = ∃x.¬P
            if let ASTNode::Quantifier { quant_type: QuantifierType::Forall, var, body } = inner.as_ref() {
                return ASTNode::Quantifier {
                    quant_type: QuantifierType::Exists,
                    var: var.clone(),
                    body: Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: Some(body.clone()) }),
                };
            }
            // ¬(∃x.P) = ∀x.¬P
            if let ASTNode::Quantifier { quant_type: QuantifierType::Exists, var, body } = inner.as_ref() {
                return ASTNode::Quantifier {
                    quant_type: QuantifierType::Forall,
                    var: var.clone(),
                    body: Box::new(ASTNode::Connective { op: ConnectiveType::Not, left: None, right: Some(body.clone()) }),
                };
            }
            // Already in NNF
            node.clone()
        }
        _ => ASTNode::Connective { op: ConnectiveType::Not, left: None, right: Some(Box::new(node.clone())) },
    }
}

fn is_literal_true(node: &ASTNode) -> bool {
    if let ASTNode::Literal { value } = node {
        match value {
            LiteralValue::Bool(b) => *b,
            LiteralValue::Int(i) => *i != 0,
            LiteralValue::Float(fl) => *fl != 0.0,
            LiteralValue::String(s) => !s.is_empty() && s != "false" && s != "0" && s != "False",
            LiteralValue::Unit => false,
        }
    } else {
        false
    }
}

fn is_literal_false(node: &ASTNode) -> bool {
    if let ASTNode::Literal { value } = node {
        !to_bool(value)
    } else {
        false
    }
}

fn simplify(node: &ASTNode) -> ASTNode {
    match node {
        ASTNode::Connective { op, left, right } => {
            match op {
                ConnectiveType::And => {
                    let left_s = simplify(left.as_ref().unwrap());
                    let right_s = simplify(right.as_ref().unwrap());
                    if is_literal_true(&right_s) { return left_s; }
                    if is_literal_false(&right_s) { return ASTNode::Literal { value: LiteralValue::Bool(false) }; }
                    if is_literal_true(&left_s) { return right_s; }
                    if is_literal_false(&left_s) { return ASTNode::Literal { value: LiteralValue::Bool(false) }; }
                    if left_s == right_s { return left_s; }
                    ASTNode::Connective { op: ConnectiveType::And, left: Some(Box::new(left_s)), right: Some(Box::new(right_s)) }
                }
                ConnectiveType::Or => {
                    let left_s = simplify(left.as_ref().unwrap());
                    let right_s = simplify(right.as_ref().unwrap());
                    if is_literal_false(&right_s) { return left_s; }
                    if is_literal_true(&right_s) { return ASTNode::Literal { value: LiteralValue::Bool(true) }; }
                    if is_literal_false(&left_s) { return right_s; }
                    if is_literal_true(&left_s) { return ASTNode::Literal { value: LiteralValue::Bool(true) }; }
                    if left_s == right_s { return left_s; }
                    ASTNode::Connective { op: ConnectiveType::Or, left: Some(Box::new(left_s)), right: Some(Box::new(right_s)) }
                }
                ConnectiveType::Implies => {
                    let left_s = simplify(left.as_ref().unwrap());
                    let right_s = simplify(right.as_ref().unwrap());
                    if is_literal_true(&right_s) { return ASTNode::Literal { value: LiteralValue::Bool(true) }; }
                    if is_literal_false(&right_s) { return ASTNode::Connective { op: ConnectiveType::Not, left: None, right: Some(Box::new(left_s)) }; }
                    if is_literal_true(&left_s) { return right_s; }
                    if is_literal_false(&left_s) { return ASTNode::Literal { value: LiteralValue::Bool(true) }; }
                    ASTNode::Connective { op: ConnectiveType::Implies, left: Some(Box::new(left_s)), right: Some(Box::new(right_s)) }
                }
                ConnectiveType::Iff => {
                    let left_s = simplify(left.as_ref().unwrap());
                    let right_s = simplify(right.as_ref().unwrap());
                    if left_s == right_s { return ASTNode::Literal { value: LiteralValue::Bool(true) }; }
                    if is_literal_true(&left_s) { return right_s; }
                    if is_literal_true(&right_s) { return left_s; }
                    if is_literal_false(&left_s) { return ASTNode::Connective { op: ConnectiveType::Not, left: None, right: Some(Box::new(right_s)) }; }
                    if is_literal_false(&right_s) { return ASTNode::Connective { op: ConnectiveType::Not, left: None, right: Some(Box::new(left_s)) }; }
                    ASTNode::Connective { op: ConnectiveType::Iff, left: Some(Box::new(left_s)), right: Some(Box::new(right_s)) }
                }
                ConnectiveType::Not => {
                    negate(&simplify(right.as_ref().unwrap()))
                }
            }
        }
        ASTNode::Quantifier { quant_type, var, body } => {
            ASTNode::Quantifier { quant_type: quant_type.clone(), var: var.clone(), body: Box::new(simplify(body)) }
        }
        ASTNode::Conditional { condition, then_branch, else_branch } => {
            ASTNode::Conditional {
                condition: Box::new(simplify(condition)),
                then_branch: Box::new(simplify(then_branch)),
                else_branch: Box::new(simplify(else_branch)),
            }
        }
        _ => node.clone(),
    }
}

fn to_nnf(node: &ASTNode) -> ASTNode {
    negate(&simplify(node))
}

fn equal(a: &ASTNode, b: &ASTNode) -> bool {
    a.to_string() == b.to_string()
}

// =============================================================================
// Binding/Substitution
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct Substitution(pub HashMap<String, ASTNode>);

impl Substitution {
    pub fn apply(&self, node: &ASTNode) -> ASTNode {
        match node {
            ASTNode::Variable { name } => self.0.get(name).cloned().unwrap_or_else(|| node.clone()),
            ASTNode::Proposition { name, args } => {
                ASTNode::Proposition { name: name.clone(), args: args.iter().map(|a| self.apply(a)).collect() }
            }
            ASTNode::Function { name, args } => {
                ASTNode::Function { name: name.clone(), args: args.iter().map(|a| self.apply(a)).collect() }
            }
            ASTNode::Connective { op, left, right } => {
                ASTNode::Connective {
                    op: op.clone(),
                    left: left.as_ref().map(|l| Box::new(self.apply(l))),
                    right: right.as_ref().map(|r| Box::new(self.apply(r))),
                }
            }
            ASTNode::Quantifier { quant_type, var, body } => {
                let mut new_subst = self.0.clone();
                new_subst.remove(var);
                ASTNode::Quantifier {
                    quant_type: quant_type.clone(),
                    var: var.clone(),
                    body: Box::new(Substitution(new_subst).apply(body)),
                }
            }
            ASTNode::Conditional { condition, then_branch, else_branch } => {
                ASTNode::Conditional {
                    condition: Box::new(self.apply(condition)),
                    then_branch: Box::new(self.apply(then_branch)),
                    else_branch: Box::new(self.apply(else_branch)),
                }
            }
            ASTNode::Literal { .. } => node.clone(),
        }
    }

    pub fn compose(&self, other: &Substitution) -> Substitution {
        let mut result = self.clone();
        for (k, v) in &other.0 {
            result.0.insert(k.clone(), self.apply(v));
        }
        result
    }
}

fn alpha_equiv(a: &ASTNode, b: &ASTNode) -> bool {
    // Simplified alpha-equivalence check
    // A full implementation would require more sophisticated handling
    a.to_string() == b.to_string()
}

fn collect_free_vars(node: &ASTNode, bound: &mut HashSet<String>, vars: &mut Vec<String>) {
    match node {
        ASTNode::Variable { name } => {
            if !bound.contains(name) {
                vars.push(name.clone());
            }
        }
        ASTNode::Proposition { args, .. } | ASTNode::Function { args, .. } => {
            for arg in args { collect_free_vars(arg, &mut HashSet::new(), vars); }
        }
        ASTNode::Connective { left, right, .. } => {
            if let Some(l) = left { collect_free_vars(l, bound, vars); }
            if let Some(r) = right { collect_free_vars(r, bound, vars); }
        }
        ASTNode::Quantifier { var, body, .. } => {
            let mut new_bound = bound.clone();
            new_bound.insert(var.clone());
            collect_free_vars(body, &mut new_bound, vars);
        }
        ASTNode::Conditional { condition, then_branch, else_branch } => {
            collect_free_vars(condition, bound, vars);
            collect_free_vars(then_branch, bound, vars);
            collect_free_vars(else_branch, bound, vars);
        }
        ASTNode::Literal { .. } => {}
    }
}

pub fn free_vars(node: &ASTNode) -> Vec<String> {
    let mut vars = Vec::new();
    let mut bound = HashSet::new();
    collect_free_vars(node, &mut bound, &mut vars);
    let mut seen = HashSet::new();
    vars.into_iter().filter(|v| seen.insert(v.clone())).collect()
}

pub fn substitute(node: &ASTNode, var_name: &str, replacement: &ASTNode) -> ASTNode {
    Substitution(HashMap::from([(var_name.to_string(), replacement.clone())])).apply(node)
}

pub fn rename(node: &ASTNode, old_name: &str, new_name: &str) -> ASTNode {
    if old_name == new_name { return node.clone(); }
    Substitution(HashMap::from([(old_name.to_string(), ASTNode::Variable { name: new_name.to_string() })])).apply(node)
}

pub fn beta_reduce(node: &ASTNode) -> ASTNode {
    // Simplified - just return as-is for now
    node.clone()
}

fn fresh_var_name() -> String {
    // Simple fresh name generator
    static mut COUNTER: usize = 0;
    unsafe {
        COUNTER += 1;
        format!("_v{}", COUNTER)
    }
}