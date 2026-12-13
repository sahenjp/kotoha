use super::{ContextHints, DictLexicon, HistoryPair, normalize_reading};
use kotoha_core::{ConvertOptions, Lattice, LatticeDag};
use kotoha_dict::CompiledDict;
use serde::{Deserialize, Serialize};
use std::{
    error::Error,
    io::{self, BufRead, Write},
    path::PathBuf,
};

#[derive(Debug, clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    dict: PathBuf,
    /// Use input or reading. Supply expected for a summary, targets for a labeled DAG.
    #[arg(long)]
    jsonl: bool,
    #[arg(long, default_value = "")]
    context: String,
    #[arg(long)]
    target: Option<String>,
    /// Limit token nodes, always retaining the selected gold path.
    #[arg(long)]
    max_nodes: Option<usize>,
    /// Maximum excess path cost (defaults to 15000 with --max-nodes).
    #[arg(long)]
    max_slack: Option<i64>,
    #[arg(required_unless_present = "jsonl", conflicts_with = "jsonl")]
    reading: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Expected {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
struct Request {
    #[serde(alias = "input")]
    reading: String,
    #[serde(default, alias = "context_text")]
    context: Option<String>,
    #[serde(default)]
    history: Vec<HistoryPair>,
    #[serde(default)]
    app_domain: String,
    #[serde(alias = "target")]
    expected: Option<Expected>,
    #[serde(alias = "expected_output")]
    targets: Option<Vec<String>>,
}

#[derive(Serialize)]
struct Response {
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    dag: Option<LatticeDag>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reachable: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    node_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    edge_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gold_node_ids: Option<Option<Vec<usize>>>,
}

fn build(
    lex: &dyn kotoha_core::Lexicon,
    req: Request,
    args: &Args,
) -> Result<Response, Box<dyn Error>> {
    let reading = normalize_reading(&req.reading);
    let context = req.context.as_deref().unwrap_or(&args.context);
    let hints = if context.is_empty() && req.history.is_empty() && req.app_domain.is_empty() {
        ContextHints::default()
    } else {
        ContextHints::resolve(&reading, context, &req.app_domain, &req.history)?
    };
    let dag = Lattice::extract_dag(
        lex,
        &reading,
        ConvertOptions {
            dynamic_entries: hints.dynamic_entries,
            history_boosts: Some(&hints.history_boosts),
            ..Default::default()
        },
    );
    let summary = args.target.is_some() || req.expected.is_some();
    let targets = args
        .target
        .clone()
        .map(Expected::One)
        .or(req.expected)
        .map(|e| match e {
            Expected::One(s) => vec![s],
            Expected::Many(v) => v,
        })
        .or(req.targets);
    let gold_path = |dag: &LatticeDag| {
        targets.as_ref().map(|list| {
            list.iter()
                .filter_map(|s| dag.shortest_surface_path(s))
                .min_by_key(|p| p.0)
                .map(|p| p.1)
        })
    };
    let mut gold = gold_path(&dag);
    let dag = if args.max_nodes.is_some() || args.max_slack.is_some() {
        let protected = gold.as_ref().and_then(Option::as_deref).unwrap_or_default();
        let pruned = dag.prune(
            args.max_nodes.unwrap_or(usize::MAX),
            args.max_slack.unwrap_or(15_000),
            protected,
        );
        gold = gold_path(&pruned);
        pruned
    } else {
        dag
    };
    Ok(Response {
        reachable: gold.as_ref().map(Option::is_some),
        node_count: gold.as_ref().map(|_| dag.nodes.len()),
        edge_count: gold.as_ref().map(|_| dag.edges.len()),
        gold_node_ids: if summary { None } else { gold },
        dag: (!summary).then_some(dag),
    })
}

pub(super) fn run(mut args: Args) -> Result<(), Box<dyn Error>> {
    let dict = CompiledDict::open(&args.dict)?;
    let lex = DictLexicon(&dict);
    let mut out = io::BufWriter::new(io::stdout().lock());
    if let Some(reading) = args.reading.take() {
        serde_json::to_writer(
            &mut out,
            &build(
                &lex,
                Request {
                    reading,
                    ..Default::default()
                },
                &args,
            )?,
        )?;
        writeln!(out)?;
    } else {
        for line in io::stdin().lock().lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let result = serde_json::from_str(&line)
                .map_err(Box::<dyn Error>::from)
                .and_then(|req| build(&lex, req, &args));
            match result {
                Ok(response) => serde_json::to_writer(&mut out, &response)?,
                Err(e) => {
                    serde_json::to_writer(&mut out, &serde_json::json!({"error":e.to_string()}))?
                }
            }
            writeln!(out)?;
            out.flush()?;
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jsonl_summary_and_gold() {
        let mut lex = kotoha_core::MemoryLexicon::new();
        lex.insert("あ", "阿", 1, 1, 10);
        lex.insert("あ", "亜", 1, 1, 5);
        let args = Args {
            dict: PathBuf::new(),
            jsonl: true,
            context: String::new(),
            target: None,
            max_nodes: Some(1),
            max_slack: Some(0),
            reading: None,
        };
        let query = |line: &str| {
            let req = serde_json::from_str(line).unwrap();
            serde_json::to_value(build(&lex, req, &args).unwrap()).unwrap()
        };
        let summary = query(r#"{"reading":"ア","expected":"阿"}"#);
        assert_eq!(summary["reachable"], true);
        assert!(summary.get("nodes").is_none());
        let gold = query(r#"{"input":"ア","targets":["阿","亜"]}"#);
        let id = gold["gold_node_ids"][0].as_u64().unwrap() as usize;
        assert_eq!(gold["nodes"][id]["surface"], "亜");
        assert_eq!(gold["node_count"], 3);
        let protected = query(r#"{"input":"ア","targets":["阿"]}"#);
        assert_eq!(protected["nodes"][1]["surface"], "阿");
        assert_eq!(protected["gold_node_ids"][0], 1);
        assert_eq!(gold["reading"], "あ");
        let missing = query(r#"{"input":"ア","targets":["無"]}"#);
        assert_eq!(missing["reachable"], false);
        assert!(missing["gold_node_ids"].is_null());
    }
}
