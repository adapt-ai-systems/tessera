use crate::tokenizer::Glm53Tokenizer;

#[test]
fn glm53_bpe_chat() {
    let sample = r#"{
        "added_tokens": [
            {"id": 100, "content": "[gMASK]"},
            {"id": 101, "content": "<sop>"},
            {"id": 102, "content": "<|user|>"},
            {"id": 103, "content": "<|assistant|>"}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "H": 0, "i": 1, "Hi": 2, "Ġ": 3, "t": 4, "h": 5, "e": 6, "r": 7,
                "th": 8, "er": 9, "ther": 10, "there": 11, "Ġthere": 12, "Ċ": 13
            },
            "merges": [
                ["H", "i"], ["t", "h"], ["e", "r"], ["th", "er"], ["ther", "e"], ["Ġ", "there"]
            ]
        }
    }"#;
    let tok = Glm53Tokenizer::from_json(sample).unwrap();
    let ids = tok.encode("Hi there");
    assert_eq!(ids, vec![2, 12]);
    assert_eq!(tok.decode(&ids, true), "Hi there");
    assert_eq!(
        tok.encode_chat(&[("user".into(), "Hi".into())]),
        vec![100, 101, 102, 13, 2, 103, 13]
    );
}
