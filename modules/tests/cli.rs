use std::{io::Write, process::{Command, Stdio}};

#[test]
fn json_interface_tokenizes_and_exposes_graph() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vre-tokenizer-consciousness"))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(r#"{"text":"Aé🙂","concepts":["amber fox","blue moon"],"query":"amber fox"}"#.as_bytes()).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["tokenize"]["tokenize_result"]["count"],3);
    assert_eq!(value["graph"]["nodes"].as_array().unwrap().len(),2);
    assert!(!value["query"]["matches"].as_array().unwrap().is_empty());
}

#[test]
fn malformed_request_fails_loudly() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vre-tokenizer-consciousness"))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(br#"{"concepts":["a"],"relations":[{"from":0,"to":7,"relation":"Causes","weight":0.5}]}"#).unwrap();
    assert!(!child.wait_with_output().unwrap().status.success());
}

#[test]
fn empty_text_and_empty_graph_are_valid() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_vre-tokenizer-consciousness"))
        .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(br#"{"text":"","concepts":[],"query":""}"#).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["tokenize"]["tokenize_result"]["count"], 0);
    assert_eq!(value["graph"]["metrics"]["node_count"], 0);
    assert_eq!(value["query"]["matches"].as_array().unwrap().len(), 0);
}
