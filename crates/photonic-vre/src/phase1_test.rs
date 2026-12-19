// Phase 1 tests for Rust VRE

use photonic_vre::phase1::*;

#[test]
fn test_parse_simple() {
    let mut parser = Parser::new(vec![], "hello world".to_string());
    let ast = parser.parse();
    assert_eq!(ast.to_string(), "(hello ∧ world)");
}

#[test]
fn test_parse_proposition() {
    let mut parser = Parser::new(vec![], "works".to_string());
    let ast = parser.parse();
    assert_eq!(ast.to_string(), "works");
    match ast {
        ASTNode::Proposition { name, .. } => assert_eq!(name, "works"),
        _ => panic!("Expected Proposition"),
    }
}

#[test]
fn test_negation() {
    // Double negation elimination: ¬(¬P) = P
    let not_not = ASTNode::Connective {
        op: ConnectiveType::Not,
        left: None,
        right: Some(Box::new(ASTNode::Connective {
            op: ConnectiveType::Not,
            left: None,
            right: Some(Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![] })),
        })),
    };
    
    let result = negate(&not_not);
    match result {
        ASTNode::Proposition { name, .. } => assert_eq!(name, "P"),
        _ => panic!("Expected Proposition"),
    }
}

#[test]
fn test_demorgan() {
    // ¬(A ∧ B) = ¬A ∨ ¬B
    let and = ASTNode::Connective {
        op: ConnectiveType::And,
        left: Some(Box::new(ASTNode::Proposition { name: "A".to_string(), args: vec![] })),
        right: Some(Box::new(ASTNode::Proposition { name: "B".to_string(), args: vec![] })),
    };
    let not_and = ASTNode::Connective {
        op: ConnectiveType::Not,
        left: None,
        right: Some(Box::new(and)),
    };
    
    let result = negate(&not_and);
    match result {
        ASTNode::Connective { op: ConnectiveType::Or, left, right } => {
            assert!(matches!(left.as_ref().unwrap().as_ref(), ASTNode::Connective { op: ConnectiveType::Not, .. }));
            assert!(matches!(right.as_ref().unwrap().as_ref(), ASTNode::Connective { op: ConnectiveType::Not, .. }));
        }
        _ => panic!("Expected Or"),
    }
}

#[test]
fn test_quantifier_negation() {
    // ¬(∀x.P(x)) = ∃x.¬P(x)
    let forall = ASTNode::Quantifier {
        quant_type: QuantifierType::Forall,
        var: "x".to_string(),
        body: Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![] }),
    };
    let not_forall = ASTNode::Connective {
        op: ConnectiveType::Not,
        left: None,
        right: Some(Box::new(forall)),
    };
    
    let result = negate(&not_forall);
    match result {
        ASTNode::Quantifier { quant_type: QuantifierType::Exists, var, body } => {
            assert_eq!(var, "x");
            match body.as_ref() {
                ASTNode::Connective { op: ConnectiveType::Not, .. } => {},
                _ => panic!("Expected Not in body"),
            }
        }
        _ => panic!("Expected Quantifier"),
    }
}

#[test]
fn test_simplify() {
    // P ∧ true = P
    let and_true = ASTNode::Connective {
        op: ConnectiveType::And,
        left: Some(Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![] })),
        right: Some(Box::new(ASTNode::Literal { value: LiteralValue::Bool(true) })),
    };
    let result = simplify(&and_true);
    match result {
        ASTNode::Proposition { name, .. } => assert_eq!(name, "P"),
        _ => panic!("Expected Proposition"),
    }
    
    // P ∧ false = false
    let and_false = ASTNode::Connective {
        op: ConnectiveType::And,
        left: Some(Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![] })),
        right: Some(Box::new(ASTNode::Literal { value: LiteralValue::Bool(false) })),
    };
    let result = simplify(&and_false);
    match result {
        ASTNode::Literal { value: LiteralValue::Bool(false) } => {},
        _ => panic!("Expected Literal false"),
    }
}

#[test]
fn test_substitution() {
    let mut subst = Substitution(HashMap::from([("x".to_string(), ASTNode::Proposition { name: "P".to_string(), args: vec![] })]));
    
    // Substitute x in variable
    let v = ASTNode::Variable { name: "x".to_string() };
    let result = subst.apply(&v);
    match result {
        ASTNode::Proposition { name, .. } => assert_eq!(name, "P"),
        _ => panic!("Expected Proposition"),
    }
    
    // Substitute in connective
    let and = ASTNode::Connective {
        op: ConnectiveType::And,
        left: Some(Box::new(ASTNode::Variable { name: "x".to_string() })),
        right: Some(Box::new(ASTNode::Proposition { name: "Q".to_string(), args: vec![] })),
    };
    let result = subst.apply(&and);
    match result {
        ASTNode::Connective { left, .. } => {
            match left.as_ref().unwrap().as_ref() {
                ASTNode::Proposition { name, .. } => assert_eq!(name, "P"),
                _ => panic!("Expected Proposition"),
            }
        }
        _ => panic!("Expected Connective"),
    }
}

#[test]
fn test_alpha_equiv() {
    // ∀x.P(x) ≡ ∀y.P(y)
    let forall_x = ASTNode::Quantifier {
        quant_type: QuantifierType::Forall,
        var: "x".to_string(),
        body: Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![ASTNode::Variable { name: "x".to_string() }] }),
    };
    let forall_y = ASTNode::Quantifier {
        quant_type: QuantifierType::Forall,
        var: "y".to_string(),
        body: Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![ASTNode::Variable { name: "y".to_string() }] }),
    };
    assert!(alpha_equiv(&forall_x, &forall_y));
    
    // ∀x.P(x) ≢ ∀y.P(z)
    let forall_z = ASTNode::Quantifier {
        quant_type: QuantifierType::Forall,
        var: "y".to_string(),
        body: Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![ASTNode::Variable { name: "z".to_string() }] }),
    };
    assert!(!alpha_equiv(&forall_x, &forall_z));
}

#[test]
fn test_free_vars() {
    // Free vars in P(x) = {x}
    let prop = ASTNode::Proposition { name: "P".to_string(), args: vec![ASTNode::Variable { name: "x".to_string() }] };
    let vars = free_vars(&prop);
    assert_eq!(vars, vec!["x"]);
    
    // Free vars in ∀x.P(x) = {}
    let quant = ASTNode::Quantifier {
        quant_type: QuantifierType::Forall,
        var: "x".to_string(),
        body: Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![ASTNode::Variable { name: "x".to_string() }] }),
    };
    let vars = free_vars(&quant);
    assert!(vars.is_empty());
    
    // Free vars in ∀x.P(y) = {y}
    let quant = ASTNode::Quantifier {
        quant_type: QuantifierType::Forall,
        var: "x".to_string(),
        body: Box::new(ASTNode::Proposition { name: "P".to_string(), args: vec![ASTNode::Variable { name: "y".to_string() }] }),
    };
    let vars = free_vars(&quant);
    assert_eq!(vars, vec!["y"]);
}

#[test]
fn test_evaluator() {
    let mut evaluator = Evaluator::new();
    evaluator.env.bindings.insert("x".to_string(), LiteralValue::Bool(true));
    evaluator.env.bindings.insert("y".to_string(), LiteralValue::Bool(false));
    
    // Test variable
    let v = ASTNode::Variable { name: "x".to_string() };
    let result = evaluator.eval(&v).unwrap();
    assert!(to_bool(&result));
    
    // Test connective
    let and = ASTNode::Connective {
        op: ConnectiveType::And,
        left: Some(Box::new(ASTNode::Variable { name: "x".to_string() })),
        right: Some(Box::new(ASTNode::Variable { name: "y".to_string() })),
    };
    let result = evaluator.eval(&and).unwrap();
    assert!(!to_bool(&result));
}

#[test]
fn test_parser() {
    let mut parser = Parser::new(vec![], "works".to_string());
    let ast = parser.parse();
    assert_eq!(ast.to_string(), "works");
    match ast {
        ASTNode::Proposition { name, .. } => assert_eq!(name, "works"),
        _ => panic!("Expected Proposition"),
    }
}