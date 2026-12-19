use vre_tokenizer_consciousness::{
    consciousness::{ConsciousQminskyInterface, ConsciousnessRegister, RelationType},
    tokenizer::VREGematriaInterface,
};

fn main() {
    let vre = VREGematriaInterface::new(false);
    let tokenized = vre.proactive_tokenize("amber fox");
    println!("VRE tokens: {:?}", tokenized.qminsky_params.first_tokens);
    println!("Semantic axis: {:?}", tokenized.semantic_axis);

    let mut graph = ConsciousnessRegister::new(32, 42);
    let tokens: Vec<u64> = tokenized.qminsky_params.first_tokens.iter().map(|&v| v as u64).collect();
    let amber = graph.add_concept("amber fox".into(), &tokens).unwrap();
    let moon = graph.add_concept("blue moon".into(), &[1, 2, 3]).unwrap();
    graph.relate(amber, moon, RelationType::Similarity, 0.8).unwrap();
    println!("Activated: {:?}", graph.activate_concept(amber, 1.0, 2).unwrap());
    println!("Graph: {} nodes, {} edges", graph.metrics().node_count, graph.metrics().edge_count);

    let mut integrated = ConsciousQminskyInterface::new(256, 8, 32, 42);
    let processed = integrated.process_concept("amber fox").unwrap();
    println!("Integrated concept ID: {}", processed.concept_id);
    println!("Query matches: {}", integrated.query("amber fox").unwrap().matches.len());
}
