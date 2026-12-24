use kotoha::{build, dict::Dict, lattice::Lattice};
#[cfg(feature = "neural")]
use kotoha::{
    learn::Memory,
    session::{self, Config, Engine, Key, Mods, Session},
    worker::Worker,
};
use std::{io::BufRead, path::PathBuf};
#[cfg(feature = "neural")]
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("build") => {
            let data = PathBuf::from(&args[1]);
            let overlays: Vec<_> = ["mozc_default.tsv", "mozc_extra.tsv", "symbols_emoji.tsv"]
                .iter()
                .map(|n| data.join("overlays").join(n))
                .filter(|p| p.exists())
                .collect();
            let sudachi = data.join("sudachi");
            let sudachi = sudachi.exists().then_some(sudachi.as_path());
            build::build(&data.join("mozc_oss"), &overlays, sudachi, args[2].as_ref()).unwrap();
        }
        Some("nbest") => {
            let d = Dict::open(args[1].as_ref()).unwrap();
            let k = args[2].parse().unwrap();
            for l in std::io::stdin().lock().lines() {
                let lat = Lattice::new(&d, &l.unwrap(), 0, &[]);
                let mut out = vec![];
                for p in lat.nbest(k) {
                    let s: Vec<_> = p.segs.iter().map(|s| s.surface.as_str()).collect();
                    out.push(s.join("|"));
                }
                println!("{}", out.join("\t"));
            }
        }
        #[cfg(feature = "neural")]
        Some("brain") => {
            let gpu = args[3] != "cpu";
            let threads = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(1, 6));
            let dict = Dict::open(args[1].as_ref()).unwrap();
            let open = |gpu| kotoha::neural::Brain::open(args[2].as_ref(), gpu, threads);
            let brain = open(gpu).or_else(|| open(false)).expect("model loads");
            kotoha::worker::serve(&dict, brain);
        }
        // Types `context TAB keys` lines through a full session with the model process.
        #[cfg(feature = "neural")]
        Some("type") => {
            let exe = std::env::current_exe().unwrap();
            let device = if std::env::var_os("GPU").is_some() { "gpu" } else { "cpu" };
            let command = vec![exe, "brain".into(), (&args[1]).into(), (&args[2]).into(), device.into()];
            let mut e = Engine {
                dict: Dict::open(args[1].as_ref()).unwrap(),
                memory: Memory::default(),
                worker: Worker::new(command),
                config: Config::default(),
            };
            e.worker.start();
            while !e.worker.ready() {
                e.worker.start();
                std::thread::sleep(Duration::from_millis(20));
            }
            // Milliseconds between keys, to give the model a typist's pace.
            let gap = Duration::from_millis(args.get(3).and_then(|v| v.parse().ok()).unwrap_or(0));
            let (mut slowest, mut enter) = (Duration::ZERO, Duration::ZERO);
            for l in std::io::stdin().lock().lines() {
                let l = l.unwrap();
                let (ctx, keys) = l.split_once('\t').unwrap();
                let mut s = Session::default();
                s.set_context(ctx);
                for c in keys.chars() {
                    let t = Instant::now();
                    s.key(&mut e, Key::Char(c), Mods::default());
                    slowest = slowest.max(t.elapsed());
                    std::thread::sleep(gap);
                    s.poll(&mut e, Duration::ZERO);
                }
                let t = Instant::now();
                s.key(&mut e, Key::Enter, Mods::default());
                if s.holding() {
                    s.poll(&mut e, session::HOLD);
                    s.release(&mut e);
                }
                enter = enter.max(t.elapsed());
                println!("{}", s.view(&e).commit);
            }
            eprintln!("slowest key {slowest:.1?}, slowest commit {enter:.1?}");
        }
        // Replays `reading TAB surface` in order, correcting mistakes as a user would.
        #[cfg(feature = "neural")]
        Some("replay") => {
            let d = Dict::open(args[1].as_ref()).unwrap();
            let mut b = kotoha::neural::Brain::open(args[2].as_ref(), std::env::var_os("GPU").is_some(), 4).unwrap();
            let mut m = Memory::default();
            let learn = args[3] == "learn";
            for l in std::io::stdin().lock().lines() {
                let l = l.unwrap();
                let (reading, gold) = l.split_once('\t').unwrap();
                let hints = m.hints(reading, "");
                let lat = Lattice::new(&d, reading, 0, &hints);
                let got = b.convert(&lat, "", reading, &hints).unwrap()[0].1.clone();
                println!("{}", got.text());
                if learn && got.text() != gold {
                    for w in lat.align(gold).iter().flat_map(|p| &p.words) {
                        let part: String = reading.chars().skip(w.start).take(w.end - w.start).collect();
                        if part != w.surface && w.end - w.start >= 2 && !got.words.contains(w) {
                            m.choose(&part, &w.surface, "");
                        }
                    }
                }
            }
        }
        #[cfg(feature = "neural")]
        Some("convert") => {
            let d = Dict::open(args[1].as_ref()).unwrap();
            let mut b = kotoha::neural::Brain::open(args[2].as_ref(), std::env::var_os("GPU").is_some(), 4).unwrap();
            let set = |i: usize| args.get(i).and_then(|v| v.parse::<f32>().ok());
            b.tuning.lattice = set(3).unwrap_or(b.tuning.lattice);
            b.tuning.drafts = set(4).map_or(b.tuning.drafts, |v| v as usize);
            b.tuning.branches = set(5).map_or(b.tuning.branches, |v| v as usize);
            let (mut spent, mut n) = (std::time::Duration::ZERO, 0);
            for l in std::io::stdin().lock().lines() {
                let l = l.unwrap();
                let (ctx, reading) = l.split_once('\t').unwrap();
                let left = d.left_id(ctx);
                let lat = Lattice::new(&d, reading, left, &[]);
                let t = std::time::Instant::now();
                let r = b.convert(&lat, ctx, reading, &[]).unwrap();
                spent += t.elapsed();
                n += 1;
                println!("{}", r[0].1.text());
            }
            eprintln!("{:.1} ms per conversion", spent.as_secs_f64() * 1e3 / n as f64);
        }
        // Keeps memory lines whose surface the dictionary can produce from the reading.
        Some("spellable") => {
            let d = Dict::open(args[1].as_ref()).unwrap();
            for l in std::io::stdin().lock().lines() {
                let l = l.unwrap();
                let [_, _, reading, surface, _] = l.split('\t').collect::<Vec<_>>()[..] else { continue };
                let kana = reading.chars().count() >= 2 && reading.chars().all(kotoha::kana::is_kana);
                if kana && surface != reading && Lattice::new(&d, reading, 0, &[]).align(surface).is_some() {
                    println!("{l}");
                }
            }
        }
        _ => eprintln!("usage: kotoha build DATA OUT | nbest DICT K | brain DICT MODEL gpu|cpu"),
    }
}
