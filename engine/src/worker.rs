//! Neural conversion in a child process, so a driver fault cannot take down the host.

use crate::lattice::{Hint, Path, Seg};
use std::{
    io::{BufRead, BufReader},
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
        unix::net::UnixStream,
    },
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

/// Separators that never occur in readings or surfaces.
const FIELD: char = '\t';
const ITEM: char = '\u{1e}';
const PART: char = '\u{1f}';

pub struct Request {
    pub id: u64,
    pub context: String,
    pub reading: String,
    pub job: Job,
}

pub enum Job {
    Convert(Vec<Hint>),
    Rank(Vec<String>),
}

pub enum Reply {
    Paths(Vec<Path>),
    Scores(Vec<f32>),
}

fn strip(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

impl Request {
    pub fn encode(&self) -> String {
        let (kind, body) = match &self.job {
            Job::Convert(h) => (
                'c',
                h.iter()
                    .map(|h| {
                        format!("{}{PART}{}{PART}{}{PART}{}{PART}{}", h.start, h.end, h.bonus, h.nats, strip(&h.surface))
                    })
                    .collect::<Vec<_>>(),
            ),
            Job::Rank(t) => ('r', t.iter().map(|t| strip(t)).collect()),
        };
        format!(
            "{}{FIELD}{kind}{FIELD}{}{FIELD}{}{FIELD}{}\n",
            self.id,
            strip(&self.context),
            strip(&self.reading),
            body.join(&ITEM.to_string())
        )
    }

    pub fn decode(line: &str) -> Option<Self> {
        let f: Vec<&str> = line.trim_end_matches('\n').splitn(5, FIELD).collect();
        let [id, kind, context, reading, body] = f[..] else { return None };
        let items = body.split(ITEM).filter(|s| !s.is_empty());
        let job = match kind {
            "c" => Job::Convert(
                items
                    .filter_map(|i| {
                        let p: Vec<&str> = i.split(PART).collect();
                        let [s, e, b, n, t] = p[..] else { return None };
                        Some(Hint {
                            start: s.parse().ok()?,
                            end: e.parse().ok()?,
                            bonus: b.parse().ok()?,
                            nats: n.parse().ok()?,
                            surface: t.into(),
                        })
                    })
                    .collect(),
            ),
            "r" => Job::Rank(items.map(str::to_owned).collect()),
            _ => return None,
        };
        Some(Self { id: id.parse().ok()?, context: context.into(), reading: reading.into(), job })
    }
}

fn encode_segs(segs: &[Seg]) -> String {
    segs.iter().map(|s| format!("{}:{}:{}", s.start, s.end, s.surface)).collect::<Vec<_>>().join(&PART.to_string())
}

fn decode_segs(s: &str) -> Option<Vec<Seg>> {
    s.split(PART)
        .map(|s| {
            let mut p = s.splitn(3, ':');
            Some(Seg { start: p.next()?.parse().ok()?, end: p.next()?.parse().ok()?, surface: p.next()?.into() })
        })
        .collect()
}

pub fn encode_reply(id: u64, r: &Reply) -> String {
    let (kind, body) = match r {
        Reply::Paths(p) => (
            'c',
            p.iter()
                .map(|p| format!("{}{FIELD}{}{FIELD}{}{FIELD}{}", p.cost, p.rid, encode_segs(&p.segs), encode_segs(&p.words)))
                .collect::<Vec<_>>(),
        ),
        Reply::Scores(s) => ('r', s.iter().map(|s| s.to_string()).collect()),
    };
    format!("{id}{FIELD}{kind}{FIELD}{}\n", body.join(&ITEM.to_string()))
}

fn decode_reply(line: &str) -> Option<(u64, Reply)> {
    let mut f = line.trim_end_matches('\n').splitn(3, FIELD);
    let (id, kind, body) = (f.next()?.parse().ok()?, f.next()?, f.next()?);
    let items = body.split(ITEM).filter(|s| !s.is_empty());
    let reply = match kind {
        "c" => Reply::Paths(
            items
                .map(|i| {
                    let p: Vec<&str> = i.split(FIELD).collect();
                    let [cost, rid, segs, words] = p[..] else { return None };
                    Some(Path {
                        cost: cost.parse().ok()?,
                        rid: rid.parse().ok()?,
                        segs: decode_segs(segs)?,
                        words: decode_segs(words)?,
                    })
                })
                .collect::<Option<_>>()?,
        ),
        "r" => Reply::Scores(items.map(|s| s.parse().ok()).collect::<Option<_>>()?),
        _ => return None,
    };
    Some((id, reply))
}

/// Runs the child side: answers the newest request and drops stale ones.
#[cfg(feature = "neural")]
pub fn serve(dict: &crate::dict::Dict, mut brain: crate::neural::Brain) {
    use crate::lattice::Lattice;
    use std::io::Write;
    let slot: Arc<(Mutex<(Option<Request>, bool)>, Condvar)> = Arc::default();
    let feed = slot.clone();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if let Some(r) = Request::decode(&line) {
                feed.0.lock().unwrap().0 = Some(r);
                feed.1.notify_one();
            }
        }
        feed.0.lock().unwrap().1 = true;
        feed.1.notify_one();
    });
    // Compile GPU pipelines before the first keystroke needs them.
    let warm = Lattice::new(dict, "きょうはいいてんきですね", 0, &[]);
    let _ = brain.convert(&warm, "", "きょうはいいてんきですね", &[]);
    let mut out = std::io::stdout().lock();
    if out.write_all(b"ready\n").and_then(|()| out.flush()).is_err() {
        return;
    }
    loop {
        let req = {
            let mut g = slot.0.lock().unwrap();
            while g.0.is_none() && !g.1 {
                g = slot.1.wait(g).unwrap();
            }
            match g.0.take() {
                Some(r) => r,
                None => return,
            }
        };
        let reply = match &req.job {
            Job::Convert(hints) => {
                let l = Lattice::new(dict, &req.reading, dict.left_id(&req.context), hints);
                brain
                    .convert(&l, &req.context, &req.reading, hints)
                    .map(|v| Reply::Paths(v.into_iter().take(6).map(|p| p.1).collect()))
            }
            Job::Rank(texts) => brain.rank(&req.context, &req.reading, texts).map(Reply::Scores),
        };
        let line = encode_reply(req.id, &reply.unwrap_or(Reply::Paths(vec![])));
        if out.write_all(line.as_bytes()).and_then(|()| out.flush()).is_err() {
            return;
        }
    }
}

#[derive(Default)]
struct Inbox {
    ready: bool,
    dead: bool,
    /// Newest reply, kept until its session collects it.
    last: Option<(u64, Reply)>,
}

static ONE: u64 = 1;

/// Parent side of the conversion process.
pub struct Worker {
    command: Vec<PathBuf>,
    child: Option<(Child, UnixStream)>,
    inbox: Arc<(Mutex<Inbox>, Condvar)>,
    event: Option<Arc<OwnedFd>>,
    next: u64,
    started: Option<Instant>,
    failures: u32,
}

impl Worker {
    pub fn new(command: Vec<PathBuf>) -> Self {
        // SAFETY: plain system call; a negative result is handled by users.
        let fd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        // SAFETY: a non-negative result is a fresh descriptor owned by nobody else.
        let event = (fd >= 0).then(|| Arc::new(unsafe { OwnedFd::from_raw_fd(fd) }));
        Self { command, child: None, inbox: Arc::default(), event, next: 0, started: None, failures: 0 }
    }

    /// Descriptor that becomes readable when a reply arrives.
    pub fn event(&self) -> RawFd {
        self.event.as_ref().map_or(-1, |e| e.as_raw_fd())
    }

    pub fn ready(&self) -> bool {
        let i = self.inbox.0.lock().unwrap();
        i.ready && !i.dead
    }

    pub fn start(&mut self) {
        let dead = self.inbox.0.lock().unwrap().dead;
        if self.child.is_some() && !dead || self.command.is_empty() {
            return;
        }
        if let Some((mut c, _)) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
            self.failures += 1;
        }
        // Back off after crashes and give up when the model never stays alive.
        let wait = Duration::from_secs(5 * self.failures as u64);
        if self.failures > 4 || self.started.is_some_and(|t| t.elapsed() < wait) {
            return;
        }
        self.started = Some(Instant::now());
        let Ok((ours, theirs)) = UnixStream::pair() else { return };
        // `KOTOHA_LOG=1` keeps driver and model errors visible.
        let log = if std::env::var_os("KOTOHA_LOG").is_some() { Stdio::inherit() } else { Stdio::null() };
        let spawned = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::from(OwnedFd::from(theirs)))
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn();
        let Ok(mut child) = spawned else {
            self.failures += 1;
            return;
        };
        let stdout = child.stdout.take().unwrap();
        self.inbox = Arc::default();
        let (inbox, event) = (self.inbox.clone(), self.event.clone());
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                let mut i = inbox.0.lock().unwrap();
                if line == "ready" {
                    i.ready = true;
                } else if let Some(r) = decode_reply(&line) {
                    i.last = Some(r);
                }
                drop(i);
                inbox.1.notify_all();
                if let Some(e) = &event {
                    // SAFETY: writes eight bytes to a descriptor this thread keeps open.
                    unsafe { libc::write(e.as_raw_fd(), (&raw const ONE).cast(), 8) };
                }
            }
            inbox.0.lock().unwrap().dead = true;
            inbox.1.notify_all();
        });
        self.child = Some((child, ours));
    }

    /// Queues work and returns its id, or `None` while the model is unavailable.
    pub fn send(&mut self, context: &str, reading: &str, job: Job) -> Option<u64> {
        self.start();
        if !self.ready() {
            return None;
        }
        self.next += 1;
        let r = Request { id: self.next, context: context.into(), reading: reading.into(), job };
        let (_, pipe) = self.child.as_ref()?;
        let line = r.encode();
        // A dead or stalled child must neither signal nor block the host.
        let flags = libc::MSG_NOSIGNAL | libc::MSG_DONTWAIT;
        // SAFETY: pointer and length describe `line`.
        let sent = unsafe { libc::send(pipe.as_raw_fd(), line.as_ptr().cast(), line.len(), flags) };
        (sent == line.len() as isize).then_some(r.id)
    }

    /// Takes the reply to `id`, waiting up to `limit` for it.
    pub fn take(&self, id: u64, limit: Duration) -> Option<Reply> {
        let end = Instant::now() + limit;
        let mut i = self.inbox.0.lock().unwrap();
        loop {
            if i.last.as_ref().is_some_and(|l| l.0 == id) {
                return i.last.take().map(|l| l.1);
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() || i.dead {
                return None;
            }
            i = self.inbox.1.wait_timeout(i, left).unwrap().0;
        }
    }

    pub fn drain_event(&self) {
        let mut n = 0u64;
        // SAFETY: reads eight bytes into a local from a non-blocking descriptor.
        unsafe { libc::read(self.event(), (&mut n as *mut u64).cast(), 8) };
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some((mut c, stdin)) = self.child.take() {
            drop(stdin);
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_round_trip() {
        let hint = Hint { start: 0, end: 2, surface: "貴社".into(), bonus: -3000, nats: 4.0 };
        let r = Request { id: 7, context: "前\n文".into(), reading: "きしゃ".into(), job: Job::Convert(vec![hint]) };
        let line = r.encode();
        assert_eq!(line.matches('\n').count(), 1);
        let d = Request::decode(&line).unwrap();
        assert_eq!((d.id, d.context.as_str(), d.reading.as_str()), (7, "前文", "きしゃ"));
        assert!(matches!(&d.job, Job::Convert(h) if h[0].surface == "貴社" && h[0].bonus == -3000));

        let seg = Seg { start: 0, end: 3, surface: "10:30".into() };
        let p = Path { cost: -5, rid: 9, segs: vec![seg.clone()], words: vec![seg.clone()] };
        let (id, reply) = decode_reply(&encode_reply(3, &Reply::Paths(vec![p]))).unwrap();
        assert!(matches!(reply, Reply::Paths(p) if id == 3 && p[0].segs[0] == seg && p[0].cost == -5));
    }

    #[test]
    fn missing_program_is_harmless() {
        let mut w = Worker::new(vec!["/nonexistent/kotoha".into()]);
        assert!(w.send("", "あ", Job::Convert(vec![])).is_none());
        assert!(w.take(1, Duration::from_millis(5)).is_none());
    }
}
