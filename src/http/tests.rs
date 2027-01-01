use super::*;
use crate::Token;
use axum::{body::Body, http::Method};
use tokenizers::models::bpe::BPE;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tower::ServiceExt;

fn fixture() -> (String, Arc<Api>, mpsc::Receiver<Job>) {
    let token = Uuid::new_v4().simple().to_string();
    let (api, jobs) = Api::new(Sha256::digest(token.as_bytes()).into());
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
        ("<|message|>", 200023),
        ("<|eot|>", 200008),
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

#[tokio::test]
async fn worker_streaming_usage_and_recovery() -> Result<()> {
    use std::fs;
    let dir = tempfile::tempdir()?;
    let binary = crate::slot::mock_worker(dir.path(), &[200023, 0, 200008])?;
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
    let renderer = Arc::new(Renderer::for_test(tokenizer(), "x")?);
    let (stop, shutdown) = watch::channel(false);
    let run = tokio::spawn(worker(slot, config, renderer, api.clone(), jobs, shutdown));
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
