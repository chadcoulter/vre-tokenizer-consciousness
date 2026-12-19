use vre_tokenizer_consciousness::{tokenizer::VREGematriaInterface, consciousness::{ConsciousnessRegister, ConsciousQminskyInterface, RelationType}};

#[test]
fn tokenizer_and_register_work_without_external_source_tree() {
    let tokenizer = VREGematriaInterface::new(false);
    let encoded = tokenizer.proactive_tokenize("amber fox");
    assert!(!encoded.qminsky_params.first_tokens.is_empty());
    let mut graph = ConsciousnessRegister::new(10, 42);
    let a = graph.add_concept("amber fox".into(), &encoded.qminsky_params.first_tokens.iter().map(|&n| n as u64).collect::<Vec<_>>()).unwrap();
    let b = graph.add_concept("blue moon".into(), &[1,2,3]).unwrap();
    graph.relate(a, b, RelationType::Similarity, 0.8).unwrap();
    let activated = graph.activate_concept(a, 1.0, 2).unwrap();
    assert_eq!(activated.len(), 2);
    assert_eq!(graph.metrics().edge_count, 1);
    assert!(graph.find_path(a,b,2).is_some());
}

#[test]
fn integrated_pipeline_processes_and_queries() {
    let mut model = ConsciousQminskyInterface::new(256, 8, 32, 42);
    let result = model.process_concept("amber fox").unwrap();
    assert_eq!(result.concept_id, 0);
    assert!(!model.query("amber fox").unwrap().matches.is_empty());
}
