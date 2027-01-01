use super::*;

fn chat(options: Value) -> anyhow::Result<Normalized> {
    let mut body = json!({"messages":[{"role":"user","content":"hi"}]});
    body.as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    normalize(body, true, "dflash")
}

fn raw(options: Value) -> anyhow::Result<Normalized> {
    let mut body = json!({"prompt":"def test():"});
    body.as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    normalize(body, false, "off")
}

#[test]
fn defaults_and_aliases_do_not_assign_an_early_output_limit() {
    let default =
        chat(json!({"stop":null, "n":null, "temperature":null, "max_tokens":null})).unwrap();
    assert_eq!(default.body["model"], MODELS[0]);
    assert_eq!(default.body["spec"], "dflash");
    assert_eq!(default.body["stop"], json!([]));
    assert_eq!(default.body["tools"], json!([]));
    assert_eq!(default.body["reasoning_effort"], "xhigh");
    assert!(default.body.get("max_tokens").is_none());
    assert!(default.forced.is_empty());
    assert!(default.schemas.is_null());
    assert_eq!(default.cache_key, "");

    let custom = chat(json!({
        "model":"coder393-sp","spec":"off","max_tokens":32,"max_completion_tokens":512,
        "n":1,"temperature":0,"top_p":1,"top_k":VOCAB,"min_p":0,"presence_penalty":2,
        "frequency_penalty":-2,"seed":u64::MAX,"cache_prompt":false,"stop":" 🌐\n "
    }))
    .unwrap();
    assert_eq!(custom.body["model"], MODELS[1]);
    assert_eq!(custom.body["max_tokens"], 512);
    assert_eq!(custom.body["seed"], u64::MAX);
    assert_eq!(custom.body["stop"], json!([" 🌐\n "]));
    assert_eq!(
        raw(json!({"seed":i64::MIN})).unwrap().body["seed"],
        i64::MIN
    );
    assert_eq!(
        raw(json!({"max_tokens":3,"max_completion_tokens":null}))
            .unwrap()
            .body["max_tokens"],
        3
    );
}

#[test]
fn stop_is_bounded_in_code_points_and_preserves_overlap_and_order() {
    let stops = vec![
        "乂".repeat(1024),
        "ac".into(),
        "a".into(),
        "a".into(),
        "\0\n".into(),
    ];
    assert_eq!(
        chat(json!({"stop":stops})).unwrap().body["stop"],
        json!(stops)
    );
    assert!(raw(json!({"stop":vec!["x";32]})).is_ok());
    for stop in [
        json!(false),
        json!(0),
        json!(""),
        json!([""]),
        json!([null]),
        json!([4]),
        json!(vec!["x"; 33]),
        json!("🧪".repeat(1025)),
    ] {
        assert!(chat(json!({"stop":stop})).is_err());
    }
}

#[test]
fn validates_sampling_ranges_types_and_behavior_changing_options() {
    for input in [json!(null), json!([]), json!(true), json!("text")] {
        assert!(normalize(input, true, "dflash").is_err());
    }
    assert!(normalize(json!({"prompt":"x"}), false, "unknown").is_err());
    for bad in [
        json!({"model":null}),
        json!({"model":"coder393-SP"}),
        json!({"spec":"lookup"}),
        json!({"n":2}),
        json!({"n":1.0}),
        json!({"top_k":VOCAB+1}),
        json!({"top_k":true}),
        json!({"top_p":1.1}),
        json!({"min_p":-0.1}),
        json!({"presence_penalty":-2.1}),
        json!({"frequency_penalty":2.1}),
        json!({"temperature":"0"}),
        json!({"temperature":2.01}),
        json!({"seed":1.5}),
        json!({"max_tokens":CAP+1}),
        json!({"max_completion_tokens":0}),
        json!({"stream":1}),
        json!({"cache_prompt":"false"}),
        json!({"parallel_tool_calls":[]}),
        json!({"stream_options":{"include_usage":1}}),
        json!({"stream_options":{"include_obfuscation":true}}),
        json!({"stream_options":false}),
        json!({"modalities":["audio"]}),
        json!({"logit_bias":{"12":1}}),
        json!({"store":true}),
        json!({"service_tier":"flex"}),
        json!({"prompt_cache_retention":"24h"}),
        json!({"prompt":"mixed endpoint"}),
        json!({"repeat_penalty":1.2}),
        json!({"web_search_options":{}}),
    ] {
        let err = chat(bad.clone())
            .err()
            .unwrap_or_else(|| panic!("unexpected success {bad}"));
        assert!(public_error(&err).is_some());
    }
    assert!(public_error(&anyhow::anyhow!("plain untrusted error")).is_none());
}

#[test]
fn raw_completion_accepts_exactly_one_prompt_and_valid_token_ids() {
    for (input, output) in [
        (json!(""), json!("")),
        (json!(["a"]), json!("a")),
        (json!([0, VOCAB - 1]), json!([0, VOCAB - 1])),
        (json!([[10, 11]]), json!([10, 11])),
    ] {
        let result = raw(json!({"prompt":input, "best_of":1,"echo":false})).unwrap();
        assert_eq!(result.body["prompt"], output);
        assert!(result.body.get("reasoning_effort").is_none());
    }
    for prompt in [
        json!([]),
        json!([[]]),
        json!([true]),
        json!([1.0]),
        json!([-1]),
        json!([VOCAB]),
        json!(["a", "b"]),
        json!([[1], [2]]),
        json!(null),
        json!({}),
    ] {
        assert!(raw(json!({"prompt":prompt})).is_err());
    }
    for bad in [
        json!({"echo":true}),
        json!({"best_of":2}),
        json!({"suffix":"end"}),
        json!({"tools":[]}),
        json!({"messages":[]}),
        json!({"reasoning_effort":"low"}),
    ] {
        assert!(raw(bad).is_err());
    }
}

#[test]
fn sampled_token_without_alternatives_still_requests_worker_probabilities() {
    for k in [0, 1, 20] {
        let c = chat(json!({"logprobs":true,"top_logprobs":k})).unwrap();
        assert_eq!(c.body["n_probs"], k.max(1));
        assert_eq!(c.body["top_logprobs"], k);
        let r = raw(json!({"logprobs":k})).unwrap();
        assert_eq!(r.body["n_probs"], k.max(1));
        assert_eq!(r.body["logprobs"], k);
    }
    assert_eq!(
        chat(json!({"logprobs":true})).unwrap().body["top_logprobs"],
        0
    );
    assert_eq!(chat(json!({"n_probs":3})).unwrap().body["n_probs"], 3);
    assert!(
        raw(json!({"n_probs":5}))
            .unwrap()
            .body
            .get("logprobs")
            .is_none()
    );
    for bad in [
        json!({"logprobs":1}),
        json!({"n_probs":21}),
        json!({"top_logprobs":3}),
        json!({"logprobs":true,"top_logprobs":21}),
        json!({"logprobs":false,"n_probs":3}),
        json!({"logprobs":true,"n_probs":3,"top_logprobs":4}),
    ] {
        assert!(chat(bad).is_err());
    }
    for bad in [
        json!({"logprobs":true}),
        json!({"logprobs":-1}),
        json!({"logprobs":21}),
        json!({"top_logprobs":1}),
    ] {
        assert!(raw(bad).is_err());
    }
}

#[test]
fn cache_salt_and_prompt_key_do_not_alias_or_leak_into_messages() {
    let mut keys = HashSet::new();
    for input in [
        json!({}),
        json!({"cache_salt":"a"}),
        json!({"prompt_cache_key":"a"}),
        json!({"cache_salt":"a:b","prompt_cache_key":"c"}),
        json!({"cache_salt":"a","prompt_cache_key":"b:c"}),
        json!({"cache_salt":"a\0b","prompt_cache_key":"c"}),
        json!({"cache_salt":"a","prompt_cache_key":"b\0c"}),
    ] {
        let norm = chat(input.clone()).unwrap();
        assert_eq!(norm.cache_key, raw(input).unwrap().cache_key);
        assert_eq!(norm.body["messages"][0]["content"], "hi");
        assert!(keys.insert(norm.cache_key));
    }
    let base = chat(json!({"cache_salt":"shared","seed":1})).unwrap();
    let more = chat(json!({"cache_salt":"shared","seed":42,"metadata":{"task":"other"}})).unwrap();
    assert_eq!(base.cache_key, more.cache_key);
    for bad in [
        json!({"cache_salt":""}),
        json!({"prompt_cache_key":false}),
        json!({"cache_salt":"x".repeat(1025)}),
        json!({"metadata":{"k":1}}),
        json!({"metadata":{"k":"x".repeat(513)}}),
    ] {
        assert!(chat(bad).is_err());
    }
}

#[test]
fn supports_native_efforts_and_only_prompt_based_response_formats() {
    for effort in ["low", "medium", "high", "xhigh"] {
        let v = chat(json!({"reasoning":{"effort":effort},"chat_template_kwargs":{"reasoning_effort":effort}})).unwrap();
        assert_eq!(v.body["reasoning_effort"], effort);
    }
    let object = chat(json!({"response_format":{"type":"json_object"}})).unwrap();
    assert_eq!(
        object.body["response_format"]["json_schema"]["schema"],
        json!({"type":"object"})
    );
    let spec = json!({"type":"json_schema","json_schema":{
        "name":"Result","schema":{"type":"object","properties":{"z":{"type":"string"},"a":{"enum":[0,1]}}},
        "strict":false
    }});
    let result = chat(json!({"response_format":spec})).unwrap();
    assert_eq!(result.body["response_format"].to_string(), spec.to_string());
    for bad in [
        json!({"reasoning_effort":"minimal"}),
        json!({"reasoning_effort":"none"}),
        json!({"reasoning_effort":"high","reasoning":{"effort":"low"}}),
        json!({"chat_template_kwargs":{"enable_thinking":false}}),
        json!({"response_format":{"type":"json_schema","json_schema":{"schema":{},"strict":true}}}),
        json!({"response_format":{"type":"json_schema","json_schema":{"schema":"x"}}}),
        json!({"response_format":{"type":"grammar"}}),
    ] {
        assert!(chat(bad).is_err());
    }
}

#[test]
fn wire_parser_preserves_numbers_and_order_and_rejects_duplicate_decoded_keys() {
    let source =
        br#"{"z":[-9223372036854775808,18446744073709551615,0.0078125,true,null,"s"],"a":{"x":7}}"#;
    assert_eq!(
        serde_json::to_vec(&parse_json(source).unwrap()).unwrap(),
        source
    );
    for text in [
        r#"{"model":"coder393","model":"coder393-sp"}"#,
        r#"{"nested":[{"file":"private","\u0066ile":"next"}]}"#,
        r#"{"params":{"properties":{"k":null,"k":true}}}"#,
    ] {
        let err = parse_json(text.as_bytes()).unwrap_err();
        assert!(public_error(&err).unwrap().contains("duplicate"));
        assert!(!format!("{err:#}").contains("private"));
    }
    assert!(parse_json(b"{} true").is_err());
    assert!(parse_json(b"1e9999").is_err());
    let deep = format!("{}0{}", "[".repeat(200), "]".repeat(200));
    assert!(parse_json(deep.as_bytes()).is_err());
}

#[test]
fn opencode_replay_keeps_reasoning_parallel_calls_and_image_results_in_order() {
    let history = json!([
        {"role":"system","content":[{"type":"text","text":"a"}]},
        {"role":"developer","content":[{"type":"input_text","text":"b"}]},
        {"role":"system","content":"c"},
        {"role":"user","content":"read","timestamp":"2026-01-01","render_timestamp":true},
        {"role":"assistant","content":[{"type":"output_text","text":"checking"}],
         "recipient":"commentary","end_turn":false},
        {"role":"assistant","content":null,"reasoning_text":"planning","tool_calls":[
            {"id":"call_x","type":"function","function":{"name":"mcp__editor__read","arguments":
                r#"{"z":" 007 ","items":{"b":null,"a":[1,false]},"edit":" x\ny ","empty":""}"#}},
            {"id":"call_xy","type":"function","function":{"name":"mcp:read.lines","arguments":{"items":["A","B"],"z":true}}}
        ]},
        {"role":"tool","tool_call_id":"call_xy","content":[
            {"type":"text","text":"first"},
            {"type":"image","mimeType":"image/png","data":"eA=="},
            {"type":"text","text":"second"}
        ]},
        {"role":"tool","tool_call_id":"call_x","content":""},
        {"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,eA==","detail":"auto"}}]}
    ]);
    let norm = chat(json!({
        "messages":history,"tools":[],"stream":true,"stream_options":{"include_usage":true},
        "max_completion_tokens":4096,"prompt_cache_key":"thread","safety_identifier":"principal",
        "metadata":{"run":"test"},"store":false,
    }))
    .unwrap();
    let m = &norm.body["messages"];
    assert_eq!(m.as_array().unwrap()[..5], history.as_array().unwrap()[..5]);
    assert_eq!(m[5]["reasoning_content"], "planning");
    assert!(m[5]["content"].is_null());
    let args = &m[5]["tool_calls"][0]["function"]["arguments"];
    assert_eq!(
        args.to_string(),
        history[5]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap()
    );
    assert_eq!(m[6]["name"], "mcp:read.lines");
    assert_eq!(
        m[6]["content"][1]["image_url"],
        "data:image/png;base64,eA=="
    );
    assert_eq!(m[6]["content"][2]["text"], "second");
    assert_eq!(m[7]["name"], "mcp__editor__read");
    assert_eq!(m[7]["content"], "");
    assert!(norm.schemas.is_null());
    assert_eq!(
        m[8]["content"][0]["image_url"],
        "data:image/jpeg;base64,eA=="
    );
}

#[test]
fn responses_and_legacy_call_ids_bind_to_their_own_turn() {
    let norm = chat(json!({"messages":[
        {"role":"assistant","content":null,"reasoning_content":"plan"},
        {"role":"assistant","tool_calls":[{"id":"fc|same","function":{"name":"first","arguments":null}}]},
        {"role":"tool","tool_call_id":"fc|same","content":[{"type":"input_image","image_url":"data:image/webp;base64,eA==","detail":"original"}]},
        {"role":"assistant","reasoning":"another","tool_calls":[{"id":"fc|same","function":{"name":"next","arguments":"   "}}]},
        {"role":"tool","tool_call_id":"fc|same","content":"ok"},
        {"role":"assistant","function_call":{"name":"old","arguments":"{}"}},
        {"role":"function","name":"old","content":null},
        {"role":"assistant","content":[{"type":"refusal","refusal":"unavailable"}]}
    ],"functions":[{"name":"old","parameters":null}],"function_call":{"name":"old"}})).unwrap();
    assert_eq!(norm.forced, ["old"]);
    assert_eq!(norm.body["parallel_tool_calls"], false);
    assert_eq!(norm.body["tools"][0]["function"]["name"], "old");
    assert!(norm.body["functions"].is_array());
    let m = &norm.body["messages"];
    assert_eq!(m[2]["name"], "first");
    assert_eq!(m[4]["name"], "next");
    assert_eq!(m[3]["reasoning_content"], "another");
    for i in [1, 3, 5] {
        assert_eq!(m[i]["tool_calls"][0]["function"]["arguments"], json!({}));
    }
    assert_eq!(m[6]["role"], "tool");
    assert_eq!(
        m[7]["content"][0],
        json!({"type":"text","text":"unavailable"})
    );
}

#[test]
fn invalid_tool_history_is_rejected_without_revealing_arguments() {
    for bad in [
        json!("not private JSON"),
        json!("[]"),
        json!("null"),
        json!("true"),
        json!(1),
        json!([]),
        json!(r#"{"edit":"private","edit":"replacement"}"#),
        json!(r#"{"items":[{"x":0,"x":1}]}"#),
    ] {
        let err = chat(json!({"messages":[{"role":"assistant","tool_calls":[{
            "id":"id","function":{"name":"edit","arguments":bad}
        }]}]}))
        .err()
        .unwrap();
        assert!(!format!("{err:#}").contains("private"));
    }
    for messages in [
        json!([{"role":"assistant","function_call":{"name":"a"},"tool_calls":[{"function":{"name":"b"}}]}]),
        json!([{"role":"assistant","reasoning":"x","reasoning_content":"y"}]),
        json!([{"role":"assistant","tool_calls":[{"id":"id","function":{"name":"a"}},{"id":"id","function":{"name":"b"}}]}]),
        json!([{"role":"assistant","tool_calls":[{"id":"id","function":{"name":"a"}}]},{"role":"tool","name":"b","tool_call_id":"id","content":"x"}]),
        json!([{"role":"tool","tool_call_id":"missing","content":"x"}]),
        json!([{"role":"function","content":"missing name"}]),
        json!([{"role":"assistant","tool_calls":[{"type":"custom","custom":{"name":"edit"}}]}]),
        json!([{"role":"user","content":"hi","tool_calls":[]}]),
        json!([{"role":"assistant","tool_calls":false}]),
    ] {
        assert!(chat(json!({"messages":messages})).is_err());
    }
}

#[test]
fn inline_images_are_bounded_over_the_whole_history() {
    let part =
        json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"AQ==" }});
    let mut m = json!([
        {"role":"user","content":vec![part.clone();8]},
        {"role":"tool","name":"screen","content":vec![part.clone();8]},
    ]);
    let n = chat(json!({"messages":m})).unwrap();
    assert_eq!(
        n.body["messages"][1]["content"][7]["image_url"],
        "data:image/png;base64,AQ=="
    );
    m[1]["content"].as_array_mut().unwrap().push(part);
    assert!(chat(json!({"messages":m})).is_err());
    for part in [
        json!({"type":"input_image","file_id":"file"}),
        json!({"type":"image_url","image_url":{"url":"https://example.com/x.png"}}),
        json!({"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","detail":"low"}}),
        json!({"type":"image_url","image_url":"data:image/png;base64,AA==","url":"data:image/png;base64,AA=="}),
        json!({"type":"image","source":{"type":"base64","media_type":"text/plain","data":"MQ=="}}),
        json!({"type":"input_audio"}),
        json!({"type":"text","text":1}),
        json!(null),
    ] {
        assert!(chat(json!({"messages":[{"role":"user","content":[part]}]})).is_err());
    }
}

#[test]
fn wire_integers_never_round_even_inside_stringified_tool_arguments() {
    for number in [
        "-9223372036854775809",
        "18446744073709551616",
        "123456789012345678901234567890",
    ] {
        let args = format!(r#"{{"number":{number}}}"#);
        assert!(parse_json(args.as_bytes()).is_err());
        assert!(validate_generated_json(args.as_bytes()).is_ok());
        assert!(chat(json!({"messages":[{"role":"assistant","function_call":{"name":"edit","arguments":args}}]})).is_err());
    }
    let values = parse_json(br#"[-0,-0.0,-0e0,1e300,1.234567890123456789012345,-9223372036854775808,18446744073709551615]"#).unwrap();
    assert_eq!(values[0].as_i64(), Some(0));
    assert!(values[1].as_f64().unwrap().is_sign_negative());
    assert!(values[2].as_f64().unwrap().is_sign_negative());
    assert_eq!(values[3], 1e300);
    assert_eq!(values[5], i64::MIN);
    assert_eq!(values[6], u64::MAX);
    let quoted = json!([
        "\\",
        "\"18446744073709551616",
        "str with -0 and \\\" and 98765432109876543210987"
    ]);
    assert_eq!(parse_json(quoted.to_string().as_bytes()).unwrap(), quoted);
}

fn ordered_tools() -> Value {
    json!([
        {"type":"function","function":{
            "name":"read_long","description":"Inspect", "strict":false,"parameters":{
                "type":"object","properties":{
                    "z":{"$ref":"#/$defs/Text"},"a":{"anyOf":[{"type":"null"},{"type":"string"}]}
                },
                "$defs":{"Text":{"type":"string"}},"required":["z","a"]
            }
        }},
        {"type":"namespace","name":"mcp__fs","description":"local","defer_loading":true,"tools":[
            {"type":"function","name":"read","defer_loading":false,"parameters":{}},
            {"type":"function","function":{"name":"read_lines","defer_loading":true}}
        ]},
        {"type":"function","name":"read","parameters":null}
    ])
}

#[test]
fn ordered_schema_and_forced_choices_handle_overlapping_names_and_namespaces() {
    let t = ordered_tools();
    let required = chat(
        json!({"tools":t,"tool_choice":"required","parallel_tool_calls":false,
        "deferred_render_mode":"tool_name_only"}),
    )
    .unwrap();
    assert_eq!(
        required.forced,
        ["read_long", "mcp__fs.read", "mcp__fs.read_lines", "read"]
    );
    let original = &t[0]["function"]["parameters"];
    assert_eq!(
        required.schemas["read_long"].to_string(),
        original.to_string()
    );
    assert_eq!(
        required.body["tools"][0]["function"]["parameters"].to_string(),
        original.to_string()
    );
    assert_eq!(required.schemas["read"], json!({}));
    assert_eq!(
        required.body["tools"][1]["tools"][0]["function"]["defer_loading"],
        false
    );
    assert_eq!(
        required.body["tools"][1]["tools"][1]["function"]["defer_loading"],
        true
    );
    for choice in [
        json!({"type":"function","function":{"name":"read"}}),
        json!({"type":"function","name":"read"}),
    ] {
        let selected = chat(json!({"tools":t,"tool_choice":choice})).unwrap();
        assert_eq!(selected.forced, ["read"]);
        assert_eq!(selected.schemas, json!({"read":{}}));
        assert_eq!(selected.body["tools"], required.body["tools"]);
    }
    let disabled = chat(json!({"tools":t,"tool_choice":"none"})).unwrap();
    assert_eq!(disabled.body["tools"], json!([]));
    assert!(disabled.schemas.is_null());
    assert!(disabled.forced.is_empty());
}

#[test]
fn allowed_tool_subsets_select_in_declaration_order_and_filter_namespace_members() {
    let options = json!({"tools":ordered_tools(),"tool_choice":{
        "type":"allowed_tools","allowed_tools":{"mode":"required","tools":[
            {"type":"function","function":{"name":"read"}},
            {"type":"function","function":{"name":"mcp__fs.read_lines"}}
        ]}
    }});
    let norm = chat(options.clone()).unwrap();
    assert_eq!(norm.forced, ["mcp__fs.read_lines", "read"]);
    assert_eq!(norm.schemas.as_object().unwrap().len(), 2);
    assert_eq!(norm.body["tools"].as_array().unwrap().len(), 2);
    assert_eq!(norm.body["tools"][0]["tools"].as_array().unwrap().len(), 1);
    assert_eq!(
        norm.body["tools"][0]["tools"][0]["function"]["name"],
        "read_lines"
    );
    let mut auto = options;
    auto["tool_choice"]["allowed_tools"]["mode"] = "auto".into();
    auto["tool_choice"]["allowed_tools"]["tools"] = json!([
        {"type":"function","function":{"name":"mcp__fs.read"}}
    ]);
    let eager = chat(auto).unwrap();
    assert!(eager.forced.is_empty());
    assert_eq!(eager.body["tools"][0]["defer_loading"], false);
    assert_eq!(
        eager.body["tools"][0]["tools"][0]["function"]["name"],
        "read"
    );
}

#[test]
fn reject_ambiguous_tools_unknown_selection_and_unsupported_constraints() {
    for bad_name in [
        "",
        "user",
        "commentary",
        "self",
        "call\nme",
        "<|message|>",
        "x y",
        "x/y",
        "bad\0name",
        &"x".repeat(129),
    ] {
        assert!(!valid_function_name(bad_name));
        assert!(chat(json!({"tools":[{"type":"function","function":{"name":bad_name}}]})).is_err());
    }
    for valid in [
        "mcp:editor.read-lines",
        "mcp__grep__search",
        "EditFile_v2",
        &"x".repeat(128),
    ] {
        assert!(valid_function_name(valid));
    }
    for bad in [
        json!({"tools":[{"type":"custom","name":"apply_patch"}]}),
        json!({"tools":[{"type":"function","name":"x","strict":true}]}),
        json!({"tools":[{"type":"function","name":"x","parameters":[] }]}),
        json!({"tools":[{"type":"function","name":"x","parameters":{"properties":[]}}]}),
        json!({"tools":[{"type":"function","name":"x"},{"type":"function","function":{"name":"x"}}]}),
        json!({"tools":[{"type":"namespace","name":"m","tools":[{"name":"r"}]},{"name":"m.r"}]}),
        json!({"tools":[],"functions":[]}),
        json!({"functions":[{"name":"x"}],"parallel_tool_calls":true}),
        json!({"tool_choice":"required"}),
        json!({"tool_choice":"sometimes"}),
        json!({"tools":ordered_tools(),"tool_choice":{"type":"function","name":"unknown"}}),
        json!({"tools":ordered_tools(),"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[]}}),
        json!({"tools":ordered_tools(),"tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"unknown"}]}}),
    ] {
        assert!(chat(bad.clone()).is_err(), "unexpected success {bad}");
    }
}

#[test]
fn native_tool_output_order_must_preserve_same_name_association() {
    let a = json!({"id":"a","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}});
    let b = json!({"id":"b","type":"function","function":{"name":"read","arguments":"{\"path\":\"b\"}"}});
    let c = json!({"id":"c","type":"function","function":{"name":"list","arguments":"{}"}});
    let first = json!({"role":"tool","tool_call_id":"a","content":"1"});
    let second = json!({"role":"tool","tool_call_id":"b","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]});
    let other = json!({"role":"tool","tool_call_id":"c","content":"ok"});
    let history = |x, y| {
        chat(json!({"messages":[
            {"role":"assistant","tool_calls":[a,b,c]},other,x,y
        ]}))
    };
    let n = history(first.clone(), second.clone()).unwrap();
    let m = &n.body["messages"];
    assert_eq!(m[1]["name"], "list");
    assert_eq!(m[2]["name"], "read");
    assert_eq!(
        m[3]["content"][0]["image_url"],
        "data:image/png;base64,AA=="
    );
    let swapped = history(second.clone(), first.clone()).unwrap();
    assert_eq!(swapped.body["messages"], *m);
    let interleaved = chat(json!({"messages":[
        {"role":"assistant","tool_calls":[a]},
        {"role":"assistant","tool_calls":[b,c]},second,other,first
    ]}))
    .unwrap();
    let m = &interleaved.body["messages"];
    assert_eq!(m[2]["tool_call_id"], "a");
    assert_eq!(m[3]["tool_call_id"], "c");
    assert_eq!(m[4]["tool_call_id"], "b");
    assert_eq!(
        m[4]["content"][0]["image_url"],
        "data:image/png;base64,AA=="
    );
    for gap in [
        json!({"role":"user","content":"wait"}),
        json!({"role":"assistant","content":"checking"}),
    ] {
        assert!(
            chat(json!({"messages":[{"role":"assistant","tool_calls":[a,b]},second,gap,first]}))
                .is_err()
        );
    }
    assert!(history(json!({"role":"tool","name":"read","content":"1"}), second).is_err());
}
