package main

import (
    "bytes"
    "encoding/json"
    "fmt"
    "os"
    "os/exec"
    "path/filepath"
)

type Request struct {
    Text string `json:"text"`
    Concepts []string `json:"concepts"`
    Query string `json:"query"`
}

func Run(binary string, request Request) (map[string]any, error) {
    input, err := json.Marshal(request)
    if err != nil { return nil, err }
    cmd := exec.Command(binary)
    cmd.Stdin = bytes.NewReader(input)
    output, err := cmd.Output()
    if err != nil { return nil, fmt.Errorf("Rust module: %w", err) }
    var result map[string]any
    if err := json.Unmarshal(output, &result); err != nil { return nil, err }
    return result, nil
}

func main() {
    root, err := filepath.Abs("..")
    if err != nil { panic(err) }
    binary := os.Getenv("VRE_MODULE_BIN")
    if binary == "" { binary = filepath.Join(root, "target", "debug", "vre-tokenizer-consciousness") }
    text := "amber fox"
    if len(os.Args) > 1 { text = os.Args[1] }
    result, err := Run(binary, Request{Text:text, Concepts:[]string{text,"blue moon"}, Query:text})
    if err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
    rendered, err := json.MarshalIndent(result, "", "  ")
    if err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
    fmt.Println(string(rendered))
}
