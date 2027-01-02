//! The host handles request semantics and owns the binary CUDA worker pipe.
use std::{
    fs,
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use clap::{Args, Parser, Subcommand};
use kotowari::{
    Config, MODELS, Token, assets, channels::Channels, http, media, render::Renderer, request,
    slot::Slot,
};
use serde_json::{Value, json};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compare every BF16 payload with the published Coder393 SHA-256 manifest.
    Verify(Model),
    /// Check model layouts and SP data, then write the indexes. Use verify for full hashes.
    Prepare {
        #[command(flatten)]
        paths: Model,
        #[arg(long, env = "KOTOWARI_DIRECTION_FILE")]
        direction: Option<PathBuf>,
        /// Optionally pin the SHA-256 of the source SP GGUF.
        #[arg(long, env = "KOTOWARI_DIRECTION_SHA256")]
        direction_sha256: Option<String>,
        #[arg(long, default_value = ".")]
        output: PathBuf,
    },
    /// Run the authenticated OpenAI-compatible service.
    Serve {
        #[command(flatten)]
        engine: Engine,
        #[arg(long, env = "KOTOWARI_HOST", default_value = "127.0.0.1")]
        host: String,
        #[arg(long, env = "KOTOWARI_PORT", default_value_t = 8081)]
        port: u16,
        #[arg(long, env = "KOTOWARI_API_KEY_FILE")]
        api_key_file: Option<PathBuf>,
    },
    /// Generate text locally. Use --interactive to keep the model loaded.
    Run(Run),
    /// Render one OpenAI chat body per JSON line and output exact token IDs, without CUDA.
    Render {
        #[command(flatten)]
        paths: Model,
        #[arg(long)]
        date: Option<NaiveDate>,
        /// Write BF16 patches to a new private directory for offline comparisons.
        #[arg(long)]
        media_dir: Option<PathBuf>,
    },
    /// Write native BF16 image patches and print the patch grid, without CUDA.
    Image {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Args)]
struct Model {
    /// Coder393 BF16 directory. Render only reads tokenizer.json and chat_template.jinja.
    #[arg(long, env = "KOTOWARI_MODEL_DIR")]
    model: Option<PathBuf>,
}

fn home_path(path: &str) -> Result<PathBuf> {
    Ok(std::env::home_dir()
        .context("home directory unavailable")?
        .join(path))
}

impl Model {
    fn path(self) -> Result<PathBuf> {
        self.model
            .map_or_else(|| home_path("models/coder393/BF16"), Ok)
    }
}

#[derive(Args)]
struct Engine {
    #[command(flatten)]
    paths: Model,
    /// Run the worker in the current directory containing the prepared indexes.
    #[arg(long, env = "KOTOWARI_WORKER", default_value = "build/kotowari")]
    binary: PathBuf,
    #[arg(long, env = "KOTOWARI_CHUNK", default_value_t = 8192)]
    chunk: usize,
    #[arg(long, env = "KOTOWARI_SP_SCALE", default_value_t = 1.0)]
    scale: f32,
    #[arg(long, default_value_t = 8)]
    width: usize,
    #[arg(long, default_value = "dflash", value_parser = ["off","dflash"])]
    spec: String,
}

#[derive(Args)]
struct Run {
    #[command(flatten)]
    engine: Engine,
    #[arg(conflicts_with_all = ["file", "interactive"])]
    prompt: Option<String>,
    #[arg(long, conflicts_with = "interactive")]
    file: Option<PathBuf>,
    #[arg(long)]
    interactive: bool,
    #[arg(long)]
    raw: bool,
    #[arg(long, default_value = "coder393", value_parser = clap::builder::PossibleValuesParser::new(
        kotowari::configured_models().unwrap_or(&MODELS).iter().copied()
    ))]
    alias: String,
    #[arg(long, default_value = "low", value_parser = ["low","medium","high","xhigh"])]
    effort: String,
    #[arg(long, default_value_t = 512)]
    max_new: usize,
    #[arg(long, default_value_t = 0.0)]
    temperature: f64,
    #[arg(long)]
    seed: Option<i64>,
}

fn render(model: &Path, date: Option<NaiveDate>, media_dir: Option<PathBuf>) -> Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    let mut renderer = Renderer::new(model)?;
    if let Some(date) = date {
        renderer = renderer.with_date(date);
    }
    let mut out = io::stdout().lock();
    if let Some(root) = &media_dir {
        fs::DirBuilder::new().mode(0o700).create(root)?;
    }
    for (row, line) in io::stdin().lock().split(b'\n').enumerate() {
        let body = request::parse_json(&line?)?;
        let p = renderer.prepare(body, true, 1.0, "dflash")?.prompt;
        let mut result = json!({"ids":p.ids});
        if let Some(root) = &media_dir {
            let mut groups = Vec::new();
            for (i, im) in p.images.iter().enumerate() {
                let name = format!("{row}.{i}.bf16");
                fs::File::create_new(root.join(&name))?.write_all(&im.patches()?)?;
                groups.push(json!({
                    "patches": name, "start": im.start, "count": im.count(), "h": im.h, "w": im.w,
                    "video": im.video.is_some()
                }));
            }
            result["media"] = Value::Array(groups);
        }
        serde_json::to_writer(&mut out, &result)?;
        writeln!(out)?;
    }
    Ok(())
}

async fn run(args: Run) -> Result<()> {
    let e = args.engine;
    let renderer = Renderer::new(&e.paths.path()?)?;
    let input: Box<dyn Iterator<Item = io::Result<String>>> = if args.interactive {
        Box::new(io::stdin().lines())
    } else {
        let prompt = if let Some(path) = args.file {
            fs::read_to_string(path)?
        } else if let Some(text) = args.prompt {
            text
        } else {
            let mut text = String::new();
            io::stdin().read_to_string(&mut text)?;
            text
        };
        Box::new(std::iter::once(Ok(prompt)))
    };
    let mut slot = None;
    for line in input {
        let text = line?;
        let mut body = json!({"temperature":args.temperature,"max_tokens":args.max_new,
                              "model":args.alias,"cache_prompt":false});
        if let Some(seed) = args.seed {
            body["seed"] = seed.into();
        }
        if args.raw {
            body["prompt"] = text.into();
        } else {
            body["messages"] = json!([{"role":"user","content":text}]);
            body["reasoning_effort"] = json!(args.effort);
        }
        let prepared = renderer.prepare(body, !args.raw, e.scale, &e.spec)?;
        let n = prepared.prompt.ids.len();
        if slot.is_none() {
            slot = Some(Slot::start(&e.binary, e.chunk, e.width, e.scale).await?);
        }
        let active = slot.as_mut().context("worker unavailable")?;
        active
            .prefill(prepared.prompt, &prepared.body, &|| false)
            .await?;
        let mut decoder = Channels::new(&renderer.tok, !args.raw, prepared.schemas, vec![]);
        let mut emit = |token: Token| {
            decoder.step(token.id)?;
            Ok(decoder.done().is_none())
        };
        active
            .generate(n, &prepared.body, &prepared.forced, &mut emit, &|| false)
            .await?;
        if decoder.done().is_none() {
            decoder.finish("length")?;
        }
        let answer = decoder.message();
        let text = if args.raw {
            &answer["text"]
        } else {
            &answer["message"]["content"]
        };
        let visible = text.as_str().context("no text response")?;
        ensure!(
            args.raw || !visible.is_empty(),
            "no visible answer within generation budget"
        );
        println!("{visible}");
    }
    if let Some(mut active) = slot {
        active.close().await?;
    }
    Ok(())
}

#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Verify(paths) => {
            println!("{}", assets::verify_checkpoint(&paths.path()?)?);
            Ok(())
        }
        Command::Prepare {
            paths,
            direction,
            direction_sha256,
            output,
        } => {
            let model = paths.path()?;
            let direction = direction
                .unwrap_or_else(|| model.join("../Muse-Glimmer-1.5-30B-refusal-direction.gguf"));
            assets::prepare(&model, &direction, direction_sha256.as_deref(), &output)
        }
        Command::Serve {
            engine: e,
            host,
            port,
            api_key_file,
        } => {
            let api_key_file =
                api_key_file.map_or_else(|| home_path(".config/kotowari/api.key"), Ok)?;
            http::serve(Config {
                model: e.paths.path()?,
                binary: e.binary,
                host,
                port,
                api_key_file,
                chunk: e.chunk,
                width: e.width,
                scale: e.scale,
                spec: e.spec,
            })
            .await
        }
        Command::Run(args) => run(args).await,
        Command::Render {
            paths,
            date,
            media_dir,
        } => render(&paths.path()?, date, media_dir),
        Command::Image { input, output } => {
            let im = media::image_bytes(fs::read(input)?)?;
            let data = im.patches()?;
            fs::File::create_new(output)?.write_all(&data)?;
            println!("{}", json!({"h":im.h,"w":im.w,"tokens":im.count()}));
            Ok(())
        }
    }
}
