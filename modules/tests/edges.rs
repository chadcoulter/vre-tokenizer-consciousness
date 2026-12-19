use vre_tokenizer_consciousness::{tokenizer::{tokenize, VREGematriaInterface, CrtLevel}, consciousness::{ConsciousnessRegister, ConsciousQminskyInterface, RelationType}};

#[test]
fn tokenizer_empty_ascii_unicode_and_crt() {
    let empty = tokenize("");
    assert_eq!(empty.count, 0);
    assert_eq!(empty.residues.len(), 9);
    let mixed = tokenize("Aa ?é🙂\u{200b}");
    assert_eq!(mixed.count, "Aa ?é🙂\u{200b}".chars().count());
    assert_eq!(mixed.tokens[0], mixed.tokens[1]);
    assert_eq!(mixed.residues[0].len(), mixed.count);
    let short = VREGematriaInterface::new(false).tokenize_at_level("Ab", CrtLevel::Semantic);
    assert_eq!(short.residues.len(), 2);
}

#[test]
fn register_capacity_invalid_edge_and_activation() {
    let mut graph = ConsciousnessRegister::new(1, 42);
    assert_eq!(graph.add_concept("a".into(), &[1]).unwrap(), 0);
    assert!(graph.add_concept("b".into(), &[2]).is_err());
    assert!(graph.relate(0, 7, RelationType::Similarity, 0.3).is_err());
    assert!(graph.activate_concept(7, 1.0, 2).is_err());
    assert!(graph.find_path(0, 7, 3).is_none());
}

#[test]
fn integrated_empty_and_repeated_concepts() {
    let mut machine = ConsciousQminskyInterface::new(256, 8, 3, 42);
    machine.process_concept("").unwrap();
    machine.process_concept("echo").unwrap();
    machine.process_concept("echo").unwrap();
    assert_eq!(machine.consciousness.nodes.len(), 3);
    assert!(machine.process_concept("overflow").is_err());
    assert_eq!(machine.query("echo").unwrap().query, "echo");
}
