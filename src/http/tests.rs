use super::*;
use crate::{DUAL_MODELS, MODELS, Token};
use axum::{body::Body, http::Method};
use tokenizers::models::bpe::BPE;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tower::ServiceExt;

fn fixture() -> (String, Arc<Api>, mpsc::Receiver<Job>) {
    let token = Uuid::new_v4().simple().to_string();
    let (api, jobs) = Api::new(Sha256::digest(token.as_bytes()).into(), &MODELS);
    (format!("Bearer {token}"), api, jobs)
}

async fn get(api: &Arc<Api>, path: &str, auth: &[&str]) -> Result<(StatusCode, Value)> {
    let mut request = Request::builder().method(Method::GET).uri(path);
    for value in auth {
        request = request.header(header::AUTHORIZATION, *value);
    }
    let response = api
        .clone()
        .routes()
        .oneshot(request.body(Body::empty())?)
        .await?;
    let status = response.status();
    let body = to_bytes(response.into_body(), 4096).await?;
    Ok((status, serde_json::from_slice(&body)?))
}

#[tokio::test]
async fn media_stream_preserves_http_errors_and_in_flight_rpcs() -> Result<()> {
    let fast = open_during_prefill(
        async { Err::<(), _>(ImageDecodeError.into()) },
        Duration::from_secs(5),
        || panic!("an invalid image must not open the stream"),
    )
    .await;
    assert!(fast.unwrap_err().is::<ImageDecodeError>());
    for disconnected in [false, true] {
        let (start, ready) = oneshot::channel();
        let mut drained = false;
        let result = time::timeout(
            Duration::from_secs(2),
            open_during_prefill(
                async {
                    ready.await?;
                    drained = true;
                    Ok(42)
                },
                Duration::ZERO,
                || {
                    start.send(()).expect("prefill future dropped early");
                    ensure!(!disconnected, "closed stream");
                    Ok(())
                },
            ),
        )
        .await?;
        assert!(drained);
        if disconnected {
            assert!(result.is_err());
        } else {
            assert_eq!(result?, 42);
        }
    }
    Ok(())
}

#[tokio::test]
async fn metadata_auth_and_readiness() -> Result<()> {
    let (auth, api, _jobs) = fixture();
    assert_eq!(get(&api, "/health", &[]).await?.1, json!({"status":"ok"}));
    for path in ["/slots", "/props", "/v1/models", "/unknown"] {
        assert_eq!(get(&api, path, &[]).await?.0, 401);
        assert_eq!(get(&api, path, &[&auth, &auth]).await?.0, 401);
    }
    let models = get(&api, "/v1/models", &[&auth]).await?.1;
    for (i, name) in MODELS.iter().enumerate() {
        let path = format!("/v1/models/{name}");
        assert_eq!(models["data"][i]["id"], *name);
        assert_eq!(get(&api, &path, &[&auth]).await?.1, models["data"][i]);
    }
    assert_eq!(get(&api, "/v1/models/unknown", &[&auth]).await?.0, 404);
    assert_eq!(
        get(&api, "/props", &[&auth]).await?.1["default_generation_settings"]["n_ctx"],
        CAP
    );
    let full = api.admission.acquire_many(MAX_REQUESTS as u32).await?;
    assert_eq!(
        post_body(&api, &auth, "/v1/completions", json!({}))
            .await?
            .0,
        429
    );
    drop(full);
    api.ready.store(false, Ordering::Relaxed);
    assert_eq!(get(&api, "/health", &[]).await?.0, 503);
    Ok(())
}

#[tokio::test]
async fn model_list_and_all_request_types_use_the_same_aliases() -> Result<()> {
    let expected = [
        "muse-glimmer-1.5-coder393",
        "muse-glimmer-1.5-coder393-sp",
        "muse-glimmer-1.5",
        "muse-glimmer-1.5-sp",
    ];
    for models in [&MODELS[..], &DUAL_MODELS[..]] {
        let (api, _jobs) = Api::new(Sha256::digest(b"key").into(), models);
        let auth = ["Bearer key"];
        let list = get(&api, "/v1/models", &auth).await?.1;
        assert_eq!(list["data"].as_array().unwrap().len(), models.len());
        let mut render = Renderer::for_test(tokenizer(), "x")?;
        render.models = models;
        for (i, name) in expected.iter().enumerate() {
            let path = format!("/v1/models/{name}");
            let (status, details) = get(&api, &path, &auth).await?;
            if i < models.len() {
                assert_eq!(status, 200);
                assert_eq!(details["id"], *name);
                assert_eq!(details, list["data"][i]);
            } else {
                assert_eq!(status, 404);
            }
            for (endpoint, body) in [
                (Endpoint::Text, json!({"model":name,"prompt":[42]})),
                (
                    Endpoint::Chat,
                    json!({"model":name,"messages":[{"role":"user","content":"x"}]}),
                ),
                (Endpoint::Responses, json!({"model":name,"input":"x"})),
            ] {
                let result = prepare(&render, endpoint, Bytes::from(body.to_string()), 0.5, "off");
                if i < models.len() {
                    let (prepared, _) = result.expect("model enabled");
                    assert_eq!(prepared.body["model"], *name);
                    let variant = [(0, 0.), (1, 0.5), (2, 0.), (3, 0.5)][i];
                    assert_eq!(prepared.prompt.variant, variant);
                } else {
                    assert_eq!(result.err().expect("model disabled").status(), 404);
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn validation_errors_are_safe() -> Result<()> {
    let render = Renderer::for_test(Tokenizer::new(BPE::default()), "")?;
    for (data, endpoint, code, name) in [
        (
            r#"{"model":"hidden"}"#,
            Endpoint::Text,
            404,
            "model_not_found",
        ),
        (
            r#"{"messages": "hidden"}"#,
            Endpoint::Chat,
            400,
            "invalid_request_error",
        ),
        (
            r#"{"input":"hidden","input":"x"}"#,
            Endpoint::Responses,
            400,
            "invalid_request_error",
        ),
        (
            r#"{"prompt": "hidden","#,
            Endpoint::Text,
            400,
            "invalid_request_error",
        ),
        (
            r#"{"prompt":[0],"max_tokens":1048576}"#,
            Endpoint::Text,
            400,
            "context_length_exceeded",
        ),
    ] {
        let error = prepare(
            &render,
            endpoint,
            Bytes::from_static(data.as_bytes()),
            1.,
            "off",
        )
        .err()
        .expect("invalid request");
        assert_eq!(error.status(), code);
        let bytes = to_bytes(error.into_body(), 4096).await?;
        let body: Value = serde_json::from_slice(&bytes)?;
        assert_eq!(body["error"]["code"], name);
        assert!(!body.to_string().contains("hidden"));
    }
    Ok(())
}

#[tokio::test]
async fn disconnect_cancels_queued_and_active_requests() -> Result<()> {
    time::timeout(Duration::from_secs(5), async {
        let (auth, api, mut jobs) = fixture();
        let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(axum::serve(listener, api.clone().routes()).into_future());
        let send = async || -> Result<TcpStream> {
            let mut socket = TcpStream::connect(addr).await?;
            socket.write_all(format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: {auth}\r\nContent-Length: 2\r\n\r\n{{}}"
            ).as_bytes()).await?;
            Ok(socket)
        };
        let client = send().await?;
        let job = jobs.recv().await.unwrap();
        let mut queued = Some(send().await?);
        for n in [1, 0] {
            if n == 0 { drop(queued.take()); }
            while get(&api, "/slots", &[&auth]).await?.1[0]["queued"] != n {
                tokio::task::yield_now().await;
            }
        }
        drop(client);
        while !job.output.closed() { tokio::task::yield_now().await; }
        drop(job);
        let mut client = send().await?;
        let mut job = jobs.recv().await.unwrap();
        job.output.stream();
        job.output.send(Event::default().data("hello"))?;
        let mut buffer = [0; 1024];
        assert!(client.read(&mut buffer).await? > 0);
        drop(client);
        while !job.output.closed() { tokio::task::yield_now().await; }
        drop(job);
        server.abort();
        Ok(())
    }).await?
}

fn tokenizer() -> Tokenizer {
    let vocab = [
        ("x", 0),
        ("y", 1),
        ("ðŁ", 2),
        ("Įį", 3),
        (" to=f", 4),
        (r#"<atem:invoke name="f"></atem:invoke>"#, 5),
        ("assistant to=f", 6),
        (r#"{"k":"v"}"#, 7),
        (r#"<atem:parameter name="k">cut"#, 8),
        (" to=self", 9),
        ("plan to=", 10),
        ("commentary", 11),
        ("assistant to=commentary", 12),
        ("<|message|>", 200023),
        ("<|eot|>", 200008),
        ("<|patch|>", 200092),
    ]
    .into_iter()
    .map(|(word, id)| (word.to_owned(), id))
    .collect();
    Tokenizer::new(
        tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .build()
            .unwrap(),
    )
}

#[test]
fn logprobs_handle_utf8_offsets_and_hidden_suffixes() -> Result<()> {
    let tok = tokenizer();
    let sample = |id| Token {
        id,
        probs: Some(vec![(id, -0.5), (0, -0.25)]),
    };
    let mut raw = Logprobs::new(&json!({"logprobs":1}), false);
    raw.offset = 12;
    for id in [2, 3, 1, 0] {
        raw.capture(sample(id), true);
    }
    raw.emit(&tok, "🌍y".len())?;
    let scores = serde_json::to_value(raw.take())?;
    assert_eq!(scores["text_offset"], json!([12, 12, 13]));
    assert_eq!(scores["token_logprobs"], json!([-0.5, -0.5, -0.5]));
    assert_eq!(scores["top_logprobs"][0], json!({"x":-0.25}));
    let mut chat = Logprobs::new(&json!({"logprobs":true}), true);
    chat.capture(sample(1), true);
    chat.boundary();
    for id in [2, 3] {
        chat.capture(sample(id), true);
    }
    chat.emit(&tok, 4)?;
    let scores = serde_json::to_value(chat.take())?;
    assert_eq!(scores["content"][0]["bytes"], json!([240, 159]));
    assert_eq!(scores["content"][1]["bytes"], json!([140, 141]));
    assert_eq!(scores["content"][0]["top_logprobs"], json!([]));
    Ok(())
}

async fn post_body(
    api: &Arc<Api>,
    auth: &str,
    path: &str,
    body: Value,
) -> Result<(StatusCode, String)> {
    let request = Request::post(path)
        .header(header::AUTHORIZATION, auth)
        .body(Body::from(body.to_string()))?;
    let response = api.clone().routes().oneshot(request).await?;
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 65536).await?;
    Ok((status, String::from_utf8(bytes.into())?))
}

async fn mock_server(
    dir: &std::path::Path,
    template: &str,
    tokens: &[u32],
) -> Result<(
    String,
    Arc<Api>,
    watch::Sender<bool>,
    tokio::task::JoinHandle<Result<()>>,
)> {
    let binary = crate::slot::mock_worker(dir, tokens)?;
    let slot = Slot::start(&binary, 8192, 8, 1.).await?;
    let config = Config {
        binary,
        model: Default::default(),
        host: String::new(),
        port: 0,
        api_key_file: Default::default(),
        chunk: 8192,
        width: 8,
        scale: 1.,
        spec: "off".into(),
    };
    let (auth, api, jobs) = fixture();
    let renderer = Arc::new(Renderer::for_test(tokenizer(), template)?);
    let (stop, shutdown) = watch::channel(false);
    let run = tokio::spawn(worker(slot, config, renderer, api.clone(), jobs, shutdown));
    Ok((auth, api, stop, run))
}

#[tokio::test]
async fn responses_close_calls_at_muse_boundaries() -> Result<()> {
    let dir = tempfile::tempdir()?;
    // A complete ATEM invocation, a JSON invocation whose arguments are
    // flushed at EOM, and a third invocation cut off inside a parameter.
    let tokens = [
        4, 200023, 5, 200007, 200022, 6, 200023, 7, 200007, 200022, 6, 200023, 8,
    ];
    let (auth, api, stop, run) = mock_server(dir.path(), "x", &tokens).await?;
    for (budget, completed, open) in [
        (4, 1, false),
        (6, 1, false),
        (7, 1, true),
        (9, 2, false),
        (13, 2, true),
    ] {
        for stream in [true, false] {
            let request = json!({"input":"x","max_output_tokens":budget,"stream":stream,
                "tools":[{"type":"function","name":"f"}]});
            let (status, text) = post_body(&api, &auth, "/v1/responses", request).await?;
            assert_eq!(status, 200);
            let response: Value = if stream {
                let events: Vec<Value> = text
                    .lines()
                    .filter_map(|s| s.strip_prefix("data: "))
                    .map(serde_json::from_str)
                    .collect::<Result<_, _>>()?;
                for (i, e) in events.iter().enumerate() {
                    assert_eq!(e["sequence_number"], i);
                }
                let end = events.last().unwrap();
                assert_eq!(end["type"], "response.incomplete");
                for kind in [
                    "response.function_call_arguments.done",
                    "response.output_item.done",
                ] {
                    let done: Vec<_> = events.iter().filter(|e| e["type"] == kind).collect();
                    assert_eq!(done.len(), completed);
                    for (i, event) in done.iter().enumerate() {
                        assert_eq!(event["output_index"], i);
                        let item = &end["response"]["output"][i];
                        if let Some(args) = event.get("arguments") {
                            assert_eq!(args, &item["arguments"]);
                        } else {
                            assert_eq!(&event["item"], item);
                        }
                    }
                }
                end["response"].clone()
            } else {
                serde_json::from_str(&text)?
            };
            assert_eq!(response["status"], "incomplete");
            assert_eq!(response["usage"]["output_tokens"], budget);
            let items = response["output"].as_array().unwrap();
            assert_eq!(items.len(), completed + usize::from(open));
            for (i, item) in items[..completed].iter().enumerate() {
                assert_eq!(item["status"], "completed");
                assert_eq!(item["arguments"], ["{}", r#"{"k":"v"}"#][i]);
            }
            if open {
                assert_eq!(items[completed]["status"], "incomplete");
                assert!(responses::prepare(json!({"input":items})).is_err());
            }
            let (chat, _) = responses::prepare(json!({"input":items[..completed]}))?;
            crate::request::normalize(chat, true, "off")?;
        }
    }
    stop.send(true)?;
    run.await?
}

#[tokio::test]
async fn responses_keep_adjacent_messages_and_count_mixed_reasoning_tokens() -> Result<()> {
    let dir = tempfile::tempdir()?;
    // "plan to=" is a single token that straddles an implicit header. The
    // following "commentary" token belongs entirely to that header.
    let tokens = [
        9, 200023, 10, 11, 200023, 0, 200007, 200022, 12, 200023, 1, 200008,
    ];
    let (auth, api, stop, run) = mock_server(dir.path(), "x", &tokens).await?;
    let (_, text) = post_body(&api, &auth, "/v1/responses", json!({"input":"x"})).await?;
    let response: Value = serde_json::from_str(&text)?;
    assert_eq!(
        response["usage"]["output_tokens_details"]["reasoning_tokens"],
        1
    );
    let items = response["output"].as_array().unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(items[0]["content"][0]["text"], "plan");
    for (item, expected) in items[1..].iter().zip(["x", "y"]) {
        assert_eq!(item["phase"], "commentary");
        assert_eq!(item["content"][0]["text"], expected);
    }
    let (_, text) = post_body(
        &api,
        &auth,
        "/v1/chat/completions",
        json!({"messages":[{"role":"user","content":"x"}],"stream":true}),
    )
    .await?;
    let deltas: Vec<Value> = text
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .take_while(|s| *s != "[DONE]")
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let deltas: Vec<_> = deltas.iter().map(|v| &v["choices"][0]["delta"]).collect();
    assert_eq!(
        deltas,
        [
            &json!({"role":"assistant","content":""}),
            &json!({"reasoning_content":"plan"}),
            &json!({"content":"x"}),
            &json!({"content":"y"}),
            &json!({})
        ]
    );
    stop.send(true)?;
    run.await?
}

#[tokio::test]
async fn media_stream_handshake_and_disconnect() -> Result<()> {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use std::{fs, io::Cursor};

    let dir = tempfile::tempdir()?;
    let (auth, api, stop, run) = mock_server(dir.path(), "<|patch|>", &[200023, 0, 200008]).await?;
    let pid = dir.path().join("pid");
    let before = fs::read(&pid)?;
    let pause = dir.path().join("pause");
    let trace = dir.path().join("commands");
    let chat = "/v1/chat/completions";
    let prompt = |bytes: &[u8]| {
        json!({
            "stream":true, "cache_prompt":false,
            "messages":[{"role":"user","content":[{"type":"image_url",
                "image_url":format!("data:image/png;base64,{}", STANDARD.encode(bytes))}]}]
        })
    };
    let mut png = Cursor::new(Vec::new());
    image::RgbImage::new(28, 28).write_to(&mut png, image::ImageFormat::Png)?;
    let png = png.into_inner();
    // Keep the header valid so the error comes from the slot's lazy decoder.
    let idat = png.windows(4).position(|b| b == b"IDAT").unwrap();
    let (status, body) = post_body(&api, &auth, chat, prompt(&png[..idat + 4])).await?;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_str::<Value>(&body)?["error"]["message"],
        "Image decoding failed"
    );

    let blocked = async || -> Result<_> {
        fs::write(&pause, "")?;
        fs::write(&trace, "")?;
        let request = Request::post(chat)
            .header(header::AUTHORIZATION, &auth)
            .body(Body::from(prompt(&png).to_string()))?;
        let start = time::Instant::now();
        let mut response = Box::pin(api.clone().routes().oneshot(request));
        tokio::select! {
            _ = &mut response => anyhow::bail!("opened before prefill"),
            _ = time::sleep(Duration::from_secs(3)) => anyhow::bail!("no forward RPC"),
            _ = async {
                while !fs::read_to_string(&trace).unwrap_or_default().ends_with("forward 0 2 0\n") {
                    time::sleep(Duration::from_millis(1)).await;
                }
            } => (),
        }
        Ok((start, response))
    };
    let open = async || -> Result<_> {
        let (start, response) = blocked().await?;
        // Fast-forward Tokio only while the real subprocess is blocked.
        time::pause();
        let response = time::timeout(Duration::from_secs(6), response).await??;
        assert!(start.elapsed() >= Duration::from_secs(5));
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );
        let mut events = response.into_body().into_data_stream();
        let first = events.next().await.unwrap()?;
        assert!(std::str::from_utf8(&first)?.contains(r#""role":"assistant""#));
        let heartbeat = time::timeout(Duration::from_secs(16), events.next())
            .await?
            .unwrap()?;
        assert_eq!(&heartbeat[..], b":\n\n");
        time::resume();
        Ok(events)
    };
    let drained = async || -> Result<()> {
        fs::remove_file(&pause)?;
        drop(time::timeout(Duration::from_secs(3), api.lane.acquire()).await??);
        assert!(fs::read_to_string(&trace)?.ends_with("forward 0 2 0\n"));
        assert_eq!(fs::read(&pid)?, before);
        Ok(())
    };

    // Disconnect on either side of the handshake with a pending RPC.
    drop(blocked().await?);
    drained().await?;
    drop(open().await?);
    drained().await?;

    let events = open().await?;
    fs::remove_file(&pause)?;
    let bytes = time::timeout(
        Duration::from_secs(3),
        to_bytes(Body::from_stream(events), 65536),
    )
    .await??;
    let rest = std::str::from_utf8(&bytes)?;
    assert!(rest.contains(r#""content":"x""#));
    assert!(rest.ends_with("data: [DONE]\n\n"));
    assert_eq!(fs::read(&pid)?, before);
    stop.send(true)?;
    run.await?
}

#[tokio::test]
async fn worker_streaming_usage_and_recovery() -> Result<()> {
    use std::fs;
    let dir = tempfile::tempdir()?;
    let (auth, api, stop, run) = mock_server(dir.path(), "x", &[200023, 0, 200008]).await?;
    let chat = "/v1/chat/completions";
    let prompt = json!({"messages":[{"role":"user","content":"x"}],"logprobs":true});
    let (status, text) = post_body(&api, &auth, chat, prompt.clone()).await?;
    assert_eq!(status, 200);
    let response: Value = serde_json::from_str(&text)?;
    assert_eq!(response["choices"][0]["message"]["content"], "x");
    assert_eq!(
        response["choices"][0]["logprobs"]["content"][0]["token"],
        "x"
    );
    assert_eq!(
        response["usage"]["prompt_tokens_details"]["cache_write_tokens"],
        1
    );
    let mut stream = prompt.clone();
    stream["stream"] = true.into();
    stream["stream_options"] = json!({"include_usage":true});
    let (_, text) = post_body(&api, &auth, chat, stream).await?;
    assert!(text.ends_with("data: [DONE]\n\n"));
    let chunks: Vec<Value> = text
        .lines()
        .filter_map(|s| s.strip_prefix("data: "))
        .take_while(|s| *s != "[DONE]")
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert!(chunks.iter().all(|v| v["id"] == chunks[0]["id"]));
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "x");
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks[2]["usage"], Value::Null);
    assert_eq!(chunks[3]["choices"], json!([]));
    assert_eq!(chunks[3]["usage"]["total_tokens"], 4);
    assert_eq!(
        chunks[3]["usage"]["prompt_tokens_details"]["cached_tokens"],
        1
    );
    let (_, text) = post_body(
        &api,
        &auth,
        "/v1/responses",
        json!({"input":"x","stream":true}),
    )
    .await?;
    assert!(text.contains("event: response.output_item.done\n"));
    assert!(text.contains("event: response.completed\n"));
    assert!(!text.contains("[DONE]"));
    let (_, text) = post_body(
        &api,
        &auth,
        "/v1/completions",
        json!({"prompt":[0],"n_probs":1}),
    )
    .await?;
    let raw: Value = serde_json::from_str(&text)?;
    assert!(raw["choices"][0]["logprobs"]["content"][0]["logprob"].is_number());
    let (_, text) = post_body(
        &api,
        &auth,
        "/v1/completions",
        json!({"prompt":"x","logprobs":1}),
    )
    .await?;
    let raw: Value = serde_json::from_str(&text)?;
    let logs = &raw["choices"][0]["logprobs"];
    assert_eq!(logs["text_offset"][0], 1);
    assert_eq!(logs["top_logprobs"][0]["x"], -1.);
    assert_eq!(logs["token_logprobs"], json!([-0.5, -0.5]));

    let pid = dir.path().join("pid");
    let before = fs::read(&pid)?;
    // Abort in the middle of a native prefill. The actor must read the pending
    // acknowledgement before another request can issue its first command.
    let pause = dir.path().join("pause");
    let trace = dir.path().join("commands");
    fs::write(&pause, "")?;
    let request = {
        let api = api.clone();
        let auth = auth.clone();
        tokio::spawn(async move {
            let body = json!({"prompt":vec![0;1024],"cache_prompt":false});
            post_body(&api, &auth, "/v1/completions", body).await
        })
    };
    time::timeout(Duration::from_secs(5), async {
        while !fs::read_to_string(&trace)
            .unwrap_or_default()
            .ends_with("forward 0 128 0\n")
        {
            time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await?;
    request.abort();
    assert!(request.await.unwrap_err().is_cancelled());
    fs::remove_file(pause)?;
    assert_eq!(post_body(&api, &auth, chat, prompt.clone()).await?.0, 200);
    assert!(fs::read_to_string(&trace)?.contains("forward 0 128 0\nbegin "));
    assert_eq!(fs::read(&pid)?, before);
    fs::write(dir.path().join("crash"), "")?;
    assert_eq!(post_body(&api, &auth, chat, prompt.clone()).await?.0, 500);
    time::timeout(Duration::from_secs(5), async {
        while !api.ready.load(Ordering::Relaxed) || fs::read(&pid).unwrap_or_default() == before {
            time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await?;
    let (status, text) = post_body(&api, &auth, chat, prompt).await?;
    assert_eq!(status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&text)?["timings"]["cache_n"],
        0
    );
    stop.send(true)?;
    run.await??;
    Ok(())
}

#[tokio::test]
async fn completions_report_live_decode_tokens_and_uncached_suffix() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (auth, api, stop, run) = mock_server(dir.path(), "x", &[1, 0, 1, 200008]).await?;
    let path = "/v1/completions";
    for (ids, hit) in [(vec![0, 0], 0), (vec![0, 0, 1, 0, 1, 0], 5)] {
        let (status, body) = post_body(
            &api,
            &auth,
            path,
            json!({"prompt":ids,"max_tokens":6,"spec":"dflash"}),
        )
        .await?;
        assert_eq!(status, 200);
        let response: Value = serde_json::from_str(&body)?;
        let details = &response["usage"]["prompt_tokens_details"];
        assert_eq!(details["cached_tokens"], hit);
        assert_eq!(details["cache_write_tokens"], ids.len() - hit);
        assert_eq!(response["timings"]["cache_n"], hit);
        assert_eq!(response["timings"]["prompt_n"], ids.len() - hit);
    }
    stop.send(true)?;
    run.await?
}
