use serde::Deserialize;
use serde_json::{json, Value};
use std::{io::{self, Read}, process};
use vre_tokenizer_consciousness::{consciousness::{ConsciousQminskyInterface, RelationType}, tokenizer::VREGematriaInterface};

#[derive(Deserialize)]
struct Relation {
    from: usize,
    to: usize,
    relation: RelationType,
    weight: f64,
}
#[derive(Deserialize)]
struct Request {
    text: Option<String>,
    #[serde(default)]
    concepts: Vec<String>,
    #[serde(default)]
    relations: Vec<Relation>,
    query: Option<String>,
    #[serde(default = "default_seed")]
    seed: u64,
}
fn default_seed() -> u64 { 42 }

fn execute() -> Result<Value, String> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).map_err(|e| e.to_string())?;
    let request: Request = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    let vre = VREGematriaInterface::new(false);
    let tokens = request.text.as_ref().map(|text| vre.proactive_tokenize(text));
    let mut machine = ConsciousQminskyInterface::new(256, 8, request.concepts.len().max(1), request.seed);
    let mut processed = Vec::new();
    for concept in &request.concepts {
        processed.push(machine.process_concept(concept).map_err(|e| e.to_string())?);
    }
    for edge in request.relations {
        if !edge.weight.is_finite() || !(0.0..=1.0).contains(&edge.weight) {
            return Err("relation weight must be finite and between 0 and 1".into());
        }
        machine.consciousness.relate(edge.from, edge.to, edge.relation, edge.weight).map_err(|e| e.to_string())?;
    }
    let query = request.query.as_ref().map(|text| machine.query(text).map_err(|e| e.to_string())).transpose()?;
    let mut nodes: Vec<_> = machine.consciousness.nodes.values().collect();
    nodes.sort_by_key(|node| node.id);
    let mut edges: Vec<_> = machine.consciousness.edges.values().collect();
    edges.sort_by_key(|edge| (edge.source, edge.target, format!("{:?}", edge.relation)));
    Ok(json!({"tokenize":tokens, "processed":processed, "query":query,
        "graph":{"nodes":nodes, "edges":edges, "metrics":machine.consciousness.metrics()}}))
}

fn main() {
    match execute() {
        Ok(result) => println!("{}", result),
        Err(error) => { eprintln!("{error}"); process::exit(1); }
    }
}
