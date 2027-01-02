//! A single task owns the native pipe. Dropping an HTTP future only closes its reply
//! channel, so even a disconnect during prefill cannot interrupt an RPC mid-frame.
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::{Bytes, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::{self, Next},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokenizers::Tokenizer;
use tokio::{
    net::TcpListener,
    sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot, watch},
    time,
};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use uuid::Uuid;

use crate::{
    CAP, Config, ModelIds, Prepared,
    channels::Channels,
    render::Renderer,
    responses::{self, Responses},
    slot::{ImageDecodeError, Slot},
};

const MAX_BODY: usize = 64 * 1024 * 1024;
const MAX_REQUESTS: usize = 8;
const MAX_EVENTS: usize = 256;

fn error(status: StatusCode, code: &str, message: &str) -> Response {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        s if s.is_server_error() => "server_error",
        _ => "invalid_request_error",
    };
    (
        status,
        Json(json!({"error": {
            "message": message, "type": kind, "param": null, "code": code
        }})),
    )
        .into_response()
}

fn invalid(message: &str) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", message)
}

fn unknown_model() -> Response {
    error(StatusCode::NOT_FOUND, "model_not_found", "Unknown model")
}

fn unavailable() -> Response {
    error(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        "Model worker is unavailable",
    )
}

struct Api {
    models: ModelIds,
    key: [u8; 32],
    jobs: mpsc::Sender<Job>,
    admission: Arc<Semaphore>,
    lane: Arc<Semaphore>,
    ready: AtomicBool,
}

#[derive(Clone, Copy)]
enum Endpoint {
    Text,
    Chat,
    Responses,
}

struct Job {
    endpoint: Endpoint,
    raw: Bytes,
    output: Output,
    queue_ms: f64,
    _admission: OwnedSemaphorePermit,
    _lane: OwnedSemaphorePermit,
}

impl Api {
    fn new(key: [u8; 32], models: ModelIds) -> (Arc<Self>, mpsc::Receiver<Job>) {
        let (jobs, rx) = mpsc::channel(1);
        (
            Arc::new(Self {
                models,
                key,
                jobs,
                admission: Arc::new(Semaphore::new(MAX_REQUESTS)),
                lane: Arc::new(Semaphore::new(1)),
                ready: AtomicBool::new(true),
            }),
            rx,
        )
    }

    fn routes(self: Arc<Self>) -> Router {
        Router::new()
            .route("/health", get(status))
            .route("/slots", get(status))
            .route("/props", get(status))
            .route("/v1/models", get(status))
            .route("/v1/models/{model}", get(status))
            .route("/v1/completions", post(handle))
            .route("/v1/chat/completions", post(handle))
            .route("/v1/responses", post(handle))
            .fallback(|| async { error(StatusCode::NOT_FOUND, "not_found", "Unknown endpoint") })
            .method_not_allowed_fallback(|| async {
                error(
                    StatusCode::METHOD_NOT_ALLOWED,
                    "method_not_allowed",
                    "Method not allowed",
                )
            })
            .layer(middleware::from_fn_with_state(self.clone(), auth))
            .with_state(self)
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        let mut values = headers.get_all(header::AUTHORIZATION).iter();
        let Some(value) = values.next() else {
            return false;
        };
        let auth = value.as_bytes();
        values.next().is_none()
            && auth.len() > 7
            && auth[..7].eq_ignore_ascii_case(b"Bearer ")
            && bool::from(self.key.ct_eq(&Sha256::digest(&auth[7..])[..]))
    }
}

async fn auth(State(api): State<Arc<Api>>, req: Request, next: Next) -> Response {
    if req.uri().path() != "/health" && !api.authorized(req.headers()) {
        return (
            [(header::WWW_AUTHENTICATE, "Bearer")],
            error(
                StatusCode::UNAUTHORIZED,
                "invalid_api_key",
                "Invalid API key",
            ),
        )
            .into_response();
    }
    next.run(req).await
}

async fn status(State(api): State<Arc<Api>>, req: Request) -> Response {
    let model = |id: &str| json!({"id":id,"object":"model","created":0,"owned_by":"kotowari"});
    Json(match req.uri().path() {
        "/health" if !api.ready.load(Ordering::Relaxed) => return unavailable(),
        "/health" => json!({"status":"ok"}),
        "/slots" => {
            let busy = api.lane.available_permits() == 0;
            let queued =
                (MAX_REQUESTS - api.admission.available_permits()).saturating_sub(busy as usize);
            json!([{"id":0, "is_processing":busy, "queued":queued}])
        }
        "/props" => json!({"default_generation_settings":{"n_ctx":CAP}}),
        "/v1/models" => json!({"object":"list","data":api.models.iter().copied().map(model).collect::<Vec<_>>()}),
        path => {
            let name = path.rsplit('/').next().unwrap_or_default();
            if !api.models.contains(&name) {
                return unknown_model();
            }
            model(name)
        }
    })
    .into_response()
}

async fn handle(State(api): State<Arc<Api>>, req: Request) -> Response {
    if !api.ready.load(Ordering::Relaxed) {
        return unavailable();
    }
    // Bound uploads before collecting bytes. Only the active job expands the JSON,
    // image data and token arrays. A queued disconnect drops its own permits/bytes.
    let Ok(admission) = api.admission.clone().try_acquire_owned() else {
        return (
            [(header::RETRY_AFTER, "1")],
            error(
                StatusCode::TOO_MANY_REQUESTS,
                "queue_full",
                "Request queue is full",
            ),
        )
            .into_response();
    };
    let endpoint = match req.uri().path() {
        "/v1/responses" => Endpoint::Responses,
        "/v1/chat/completions" => Endpoint::Chat,
        _ => Endpoint::Text,
    };
    let Ok(raw) = to_bytes(req.into_body(), MAX_BODY).await else {
        return invalid("Invalid request body or request exceeds 64 MiB");
    };
    let queued = Instant::now();
    let Ok(lane) = api.lane.clone().acquire_owned().await else {
        return unavailable();
    };
    let (tx, rx) = oneshot::channel();
    let job = Job {
        endpoint,
        raw,
        output: Output::Http(tx),
        queue_ms: queued.elapsed().as_secs_f64() * 1000.,
        _admission: admission,
        _lane: lane,
    };
    if api.jobs.send(job).await.is_err() {
        return unavailable();
    }
    rx.await.unwrap_or_else(|_| unavailable())
}

// The receiver lives in the request future until headers are sent. For streaming
// requests it then lives in the response body, including while prefill runs.
enum Output {
    Http(oneshot::Sender<Response>),
    Stream(mpsc::Sender<Event>),
    Closed,
}

impl Output {
    fn closed(&self) -> bool {
        match self {
            Self::Http(tx) => tx.is_closed(),
            Self::Stream(tx) => tx.is_closed(),
            Self::Closed => true,
        }
    }

    fn reply(&mut self, response: Response) {
        if let Self::Http(tx) = std::mem::replace(self, Self::Closed) {
            let _ = tx.send(response);
        }
    }

    fn stream(&mut self) {
        let (tx, rx) = mpsc::channel(MAX_EVENTS);
        let sse = Sse::new(ReceiverStream::new(rx).map(Ok::<_, Infallible>))
            .keep_alive(KeepAlive::default());
        self.reply(([("x-accel-buffering", "no")], sse).into_response());
        *self = Self::Stream(tx);
    }

    fn send(&self, event: Event) -> Result<()> {
        if let Self::Stream(tx) = self {
            // The native token callback is synchronous. Never let a stalled
            // reader pin the only slot or grow an unbounded output queue.
            ensure!(tx.capacity() > 1, "stream stalled");
            tx.try_send(event)
                .map_err(|_| anyhow::anyhow!("closed stream"))?;
        }
        Ok(())
    }

    fn events(&self, events: Vec<Value>) -> Result<()> {
        if matches!(self, Self::Stream(_)) {
            for data in events {
                self.send(response_event(data)?)?;
            }
        }
        Ok(())
    }

    fn fail(&mut self, bridge: Option<&mut Responses>) {
        let message = "Model generation failed";
        match self {
            Self::Http(_) => self.reply(error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                message,
            )),
            Self::Stream(tx) => {
                let event = match bridge {
                    Some(r) => response_event(r.error(message)),
                    None => Event::default().json_data(json!({"error":{
                        "type":"server_error","message":message,"code":"server_error","param":null
                    }})).map_err(Into::into),
                };
                // One slot is reserved for a terminal error even on backpressure.
                if let Ok(event) = event {
                    let _ = tx.try_send(event);
                }
            }
            Self::Closed => (),
        }
    }
}

fn response_event(data: Value) -> Result<Event> {
    let name = data["type"].as_str().context("missing event name")?;
    Ok(Event::default().event(name).json_data(&data)?)
}

mod logprobs;
use logprobs::{Logprobs, Scores};

#[derive(Serialize)]
struct Completion<'a> {
    #[serde(flatten)]
    head: &'a Value,
    choices: [Choice; 1],
    usage: Value,
    timings: Value,
}

#[derive(Serialize)]
struct Choice {
    #[serde(flatten)]
    fields: Value,
    logprobs: Scores,
}

struct Reply {
    head: Value,
    chat: bool,
    include_usage: bool,
    legacy_function: bool,
    bridge: Option<Responses>,
    logs: Logprobs,
}

impl Reply {
    fn new(body: &Value, chat: bool, bridge: Option<Responses>) -> Self {
        let prefix = if chat { "chatcmpl-" } else { "cmpl-" };
        let object = if !chat {
            "text_completion"
        } else if body["stream"] == true {
            "chat.completion.chunk"
        } else {
            "chat.completion"
        };
        Self {
            head: json!({
                "id": format!("{prefix}{}", Uuid::new_v4().simple()), "object": object,
                "created": SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
                "model": body["model"]
            }),
            chat,
            include_usage: body["stream_options"]["include_usage"] == true,
            legacy_function: body["functions"].is_array(),
            bridge,
            logs: Logprobs::new(body, chat),
        }
    }

    fn start(&mut self, out: &Output) -> Result<()> {
        if let Some(bridge) = &mut self.bridge {
            out.events(bridge.start(
                self.head["model"].as_str().unwrap(),
                self.head["created"].as_u64().unwrap(),
            ))
        } else if self.chat && matches!(out, Output::Stream(_)) {
            self.chunk(out, json!({"role":"assistant","content":""}), Value::Null)
        } else {
            Ok(())
        }
    }

    fn function_call(&self, message: &mut Value) {
        if self.legacy_function
            && let Some(obj) = message.as_object_mut()
            && let Some(mut calls) = obj.remove("tool_calls")
        {
            message["function_call"] = calls[0]["function"].take();
        }
    }

    fn envelope(&self, choices: Vec<Value>) -> Value {
        let mut data = self.head.clone();
        data["choices"] = Value::Array(choices);
        if self.include_usage {
            data["usage"] = Value::Null;
        }
        data
    }

    fn chunk(&self, out: &Output, mut delta: Value, logs: Value) -> Result<()> {
        let mut choice = json!({"index":0,"finish_reason":null});
        if self.chat {
            // The Responses bridge uses this field to separate commentary
            // from the final answer. Chat exposes both through content.
            if let Some(fields) = delta.as_object_mut() {
                fields.remove("phase");
            }
            self.function_call(&mut delta);
            choice["delta"] = delta;
        } else {
            choice["text"] = delta["text"].take();
        }
        choice["logprobs"] = logs;
        out.send(Event::default().json_data(self.envelope(vec![choice]))?)
    }

    fn delta(&mut self, out: &Output, tok: &Tokenizer, delta: Value) -> Result<()> {
        if let Some(bridge) = &mut self.bridge {
            return out.events(bridge.delta(&delta));
        }
        let field = if self.chat { "content" } else { "text" };
        self.logs
            .emit(tok, delta[field].as_str().map_or(0, str::len))?;
        if matches!(out, Output::Stream(_)) {
            let logs = serde_json::to_value(self.logs.take())?;
            self.chunk(out, delta, logs)?;
        }
        Ok(())
    }

    fn finish(
        &mut self,
        out: &mut Output,
        tok: &Tokenizer,
        channels: &Channels<'_>,
        usage: Value,
        timings: Value,
    ) -> Result<()> {
        let mut reason = channels.done().context("missing finish reason")?;
        if let Some(bridge) = &mut self.bridge {
            let (result, events) = bridge.finish(reason, &usage);
            if matches!(out, Output::Stream(_)) {
                out.events(events)?;
            } else {
                out.reply(Json(result).into_response());
            }
            return Ok(());
        }
        if self.legacy_function && reason == "tool_calls" {
            reason = "function_call";
        }
        let stream = matches!(out, Output::Stream(_));
        let mut choice = if stream {
            if self.chat {
                json!({"delta":{}})
            } else {
                json!({"text":""})
            }
        } else {
            let mut msg = channels.message();
            if self.chat {
                self.function_call(&mut msg["message"]);
            }
            msg
        };
        choice["index"] = json!(0);
        choice["finish_reason"] = json!(reason);
        self.logs.emit(tok, 0)?;
        let logs = self.logs.take();
        if stream {
            choice["logprobs"] = serde_json::to_value(logs)?;
            let mut data = self.envelope(vec![choice]);
            data["timings"] = timings;
            out.send(Event::default().json_data(&data)?)?;
            if self.include_usage {
                data["choices"] = json!([]);
                data["usage"] = usage;
                out.send(Event::default().json_data(data)?)?;
            }
            out.send(Event::default().data("[DONE]"))?;
        } else {
            out.reply(
                Json(Completion {
                    head: &self.head,
                    choices: [Choice {
                        fields: choice,
                        logprobs: logs,
                    }],
                    usage,
                    timings,
                })
                .into_response(),
            );
        }
        Ok(())
    }
}

fn prepare(
    renderer: &Renderer,
    endpoint: Endpoint,
    raw: Bytes,
    scale: f32,
    spec: &str,
) -> std::result::Result<(Prepared, Reply), Response> {
    let body = crate::request::parse_json(&raw).map_err(|err| {
        if let Some(e) = err.downcast_ref::<serde_json::Error>() {
            invalid(&format!(
                "Invalid JSON at line {}, column {}",
                e.line(),
                e.column()
            ))
        } else {
            invalid(crate::request::public_error(&err).unwrap_or("Invalid JSON"))
        }
    })?;
    if let Some(model) = body.get("model")
        && !model
            .as_str()
            .is_some_and(|id| renderer.models.contains(&id))
    {
        return Err(unknown_model());
    }
    let (body, bridge) = if matches!(endpoint, Endpoint::Responses) {
        let (chat, r) = responses::prepare(body).map_err(|e| {
            invalid(
                e.downcast_ref::<&'static str>()
                    .copied()
                    .unwrap_or("Invalid Responses request"),
            )
        })?;
        (chat, Some(r))
    } else {
        (body, None)
    };
    let chat = !matches!(endpoint, Endpoint::Text);
    let mut prepared = renderer.prepare(body, chat, scale, spec).map_err(|err| {
        let reason = crate::request::public_error(&err)
            .or_else(|| err.downcast_ref::<&'static str>().copied())
            .unwrap_or("Invalid prompt, image, template arguments or context length");
        if reason == "prompt plus output exceeds 1048576 tokens" {
            error(StatusCode::BAD_REQUEST, "context_length_exceeded", reason)
        } else {
            invalid(reason)
        }
    })?;
    let mut reply = Reply::new(&prepared.body, chat, bridge);
    if !chat && prepared.body["logprobs"].is_number() {
        reply.logs.offset = match prepared.body["prompt"].as_str() {
            Some(prompt) => prompt.chars().count(),
            None => renderer
                .tok
                .decode(&prepared.prompt.ids, false)
                .map_err(|_| invalid("Invalid prompt tokens"))?
                .chars()
                .count(),
        };
    }
    // Only the sampling options and the presence of the messages key (which
    // selects chat checkpoints) are needed past tokenization.
    for field in ["prompt", "messages", "tools", "functions"] {
        if let Some(payload) = prepared.body.get_mut(field) {
            *payload = Value::Null;
        }
    }
    Ok((prepared, reply))
}

// Let fast decode errors use HTTP 400. A long prefill needs an open SSE
// connection for keepalives. Timeout only a borrow of the future: dropping
// the future itself while a worker RPC is in flight would desynchronize it.
async fn open_during_prefill<T>(
    prefill: impl Future<Output = Result<T>>,
    grace: Duration,
    open: impl FnOnce() -> Result<()>,
) -> Result<T> {
    let mut work = std::pin::pin!(prefill);
    match time::timeout(grace, work.as_mut()).await {
        Ok(result) => {
            let timing = result?;
            open()?;
            Ok(timing)
        }
        Err(_) => {
            let started = open();
            let result = work.await;
            started?;
            result
        }
    }
}

async fn infer(
    slot: &mut Slot,
    tok: &Tokenizer,
    prepared: Prepared,
    reply: &mut Reply,
    out: &mut Output,
    queue_ms: f64,
    shutdown: &watch::Receiver<bool>,
) -> Result<()> {
    let Prepared {
        body,
        prompt,
        schemas,
        forced,
    } = prepared;
    let n = prompt.ids.len();
    let stops = body["stop"]
        .as_array()
        .context("missing stops")?
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    let mut channels = Channels::new(tok, reply.chat, schemas, stops);
    channels.set_parallel(!reply.legacy_function && body["parallel_tool_calls"] != false);
    let stream = body["stream"] == true;
    let start = Instant::now();
    let timing = if stream && !prompt.images.is_empty() {
        // The ready callback and cancellation probe share this response
        // across the transition from HTTP to SSE. Never lock across await.
        let channel = std::sync::Mutex::new(&mut *out);
        let cancelled = || channel.lock().unwrap().closed() || *shutdown.borrow();
        open_during_prefill(
            slot.prefill(prompt, &body, &cancelled),
            Duration::from_secs(5),
            || {
                let mut sender = channel.lock().unwrap();
                sender.stream();
                reply.start(&sender)
            },
        )
        .await?
    } else {
        if stream {
            out.stream();
        }
        reply.start(out)?;
        slot.prefill(prompt, &body, &|| out.closed() || *shutdown.borrow())
            .await?
    };

    let mut first = None;
    let mut count: usize = 0;
    let cancelled = || out.closed() || *shutdown.borrow();
    slot.generate(
        n,
        &body,
        &forced,
        &mut |token| {
            first.get_or_insert_with(Instant::now);
            count += 1;
            let id = token.id;
            reply.logs.capture(token, channels.is_content());
            let step = channels.step_items(id)?;
            if let Some(tail) = step.closed {
                for delta in tail {
                    reply.delta(out, tok, delta)?;
                }
                if let Some(bridge) = &mut reply.bridge {
                    out.events(bridge.boundary())?;
                }
            }
            for delta in step.current {
                reply.delta(out, tok, delta)?;
            }
            if reply.chat && id == 200023 {
                reply.logs.boundary();
            }
            Ok(channels.done().is_none())
        },
        &cancelled,
    )
    .await?;
    if cancelled() {
        return Ok(());
    }
    if channels.done().is_none() {
        for delta in channels.finish("length")? {
            reply.delta(out, tok, delta)?;
        }
    }
    let first = first.context("empty worker reply")?;
    let elapsed = first.elapsed().as_secs_f64();
    let usage = json!({
        "prompt_tokens": n, "completion_tokens":count, "total_tokens":n+count,
        "prompt_tokens_details":{"cached_tokens":timing.cache_n,
            "cache_write_tokens":if body["cache_prompt"] == false { 0 } else { timing.prompt_n }},
        "completion_tokens_details":{"reasoning_tokens":channels.reasoning_tokens()}
    });
    let timings = json!({
        "cache_n":timing.cache_n, "prompt_n":timing.prompt_n, "prompt_ms":timing.prompt_ms,
        "predicted_n":count, "predicted_ms":elapsed * 1000.,
        "predicted_per_second":(count - 1) as f64 / elapsed.max(1e-9),
        "ttft_ms": (first - start).as_secs_f64() * 1000., "queue_ms": queue_ms
    });
    reply.finish(out, tok, &channels, usage, timings)
}

async fn execute(
    slot: &mut Slot,
    renderer: &Arc<Renderer>,
    config: &Config,
    job: Job,
    shutdown: &watch::Receiver<bool>,
) {
    let Job {
        endpoint,
        raw,
        mut output,
        queue_ms,
        _admission,
        _lane,
    } = job;
    if output.closed() {
        return;
    }
    let render = renderer.clone();
    let (scale, spec) = (config.scale, config.spec.clone());
    let result =
        tokio::task::spawn_blocking(move || prepare(&render, endpoint, raw, scale, &spec)).await;
    if output.closed() || *shutdown.borrow() {
        return;
    }
    match result {
        Err(_) => output.fail(None),
        Ok(Err(e)) => output.reply(e),
        Ok(Ok((prepared, mut reply))) => {
            if let Err(e) = infer(
                slot,
                &renderer.tok,
                prepared,
                &mut reply,
                &mut output,
                queue_ms,
                shutdown,
            )
            .await
                && !output.closed()
            {
                if e.is::<ImageDecodeError>() && matches!(output, Output::Http(_)) {
                    output.reply(invalid("Image decoding failed"));
                } else {
                    output.fail(reply.bridge.as_mut());
                }
            }
        }
    }
}

async fn worker(
    mut slot: Slot,
    config: Config,
    renderer: Arc<Renderer>,
    api: Arc<Api>,
    mut jobs: mpsc::Receiver<Job>,
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let mut tick = time::interval(Duration::from_secs(1));
    tick.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            biased;
            _ = shutdown.changed() => break,
            _ = tick.tick() => (),
            job = jobs.recv() => match job {
                Some(job) => execute(&mut slot, &renderer, &config, job, &shutdown).await,
                None => break,
            }
        }
        if *shutdown.borrow() {
            break;
        }
        if !slot.is_alive() {
            api.ready.store(false, Ordering::Relaxed);
            eprintln!("Model worker unavailable, restarting and discarding its cache");
            slot.close().await?;
            slot = Slot::start(&config.binary, config.chunk, config.width, config.scale).await?;
            api.ready.store(true, Ordering::Relaxed);
        }
    }
    slot.close().await
}

pub async fn serve(config: Config) -> Result<()> {
    let credential = std::fs::read(&config.api_key_file).context("Cannot read API key file")?;
    let key = credential.trim_ascii();
    ensure!(
        !key.is_empty() && key.iter().all(u8::is_ascii_graphic),
        "Invalid API key file"
    );
    let digest = Sha256::digest(key).into();
    drop(credential);
    let renderer = Arc::new(Renderer::new(&config.model)?);
    let (api, jobs) = Api::new(digest, renderer.models);
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut slot = Slot::start(&config.binary, config.chunk, config.width, config.scale).await?;
    let listener = match TcpListener::bind((config.host.as_str(), config.port)).await {
        Ok(listener) => listener,
        Err(e) => {
            slot.close().await?;
            return Err(e.into());
        }
    };
    let (stop, mut quitting) = watch::channel(false);
    let run = worker(slot, config, renderer, api.clone(), jobs, quitting.clone());
    let server = axum::serve(listener, api.clone().routes())
        .with_graceful_shutdown(async move {
            let _ = quitting.changed().await;
        })
        .into_future();
    tokio::pin!(run, server);
    let signal = tokio::select! {
        result = &mut run => return result,
        result = &mut server => {
            let _ = stop.send(true);
            run.await?;
            return result.map_err(Into::into);
        },
        result = tokio::signal::ctrl_c() => result,
        _ = term.recv() => Ok(()),
    };
    api.ready.store(false, Ordering::Relaxed);
    api.lane.close();
    let _ = stop.send(true);
    // Stop accepting connections and drain outstanding replies while the
    // slot finishes the in-flight RPC and reaps its child.
    let (closed, drained) = tokio::join!(run, time::timeout(Duration::from_secs(15), server));
    closed?;
    if let Ok(result) = drained {
        result?;
    }
    signal?;
    Ok(())
}

#[cfg(test)]
mod tests;
