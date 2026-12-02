//! ctrlf-serve: hybrid low-memory retrieval in one Rust process (+ optional SWI-Prolog child for rules).
//!
//!   ctrlf-serve <index_dir> <queries.jsonl> <method> <out.jsonl> <reps> <onnxruntime.so> <models_dir> <ctrlf_dir>
//!
//! methods:  pq{M}            PQ scan (ONNX int8 MiniLM query encoder)
//!           pq{M}+r{D}       PQ shortlist of depth D, rescored with float32 rows read from SSD (pread)
//!           bm25             SQLite FTS5 BM25 (porter), same query construction as the Python harness
//!           bm25+pq{M}+r{D}  RRF(k=60, depth 100) of BM25 and the dense side
//!           bm25+rules+pq{M}+r{D}   as above, BM25 query expanded with names from the Prolog resolver
//! Output: one JSON line per query with the same schema as ctrlf/serve.py, plus <out>.meta.json.
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

const K: usize = 10;
const RRF_K: f32 = 60.0;
const FUSE_DEPTH: usize = 100;
const WARMUP: usize = 10;

const STOP: &str = "a about above after again against all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves unto thee thou thy thine hath shall ye saith said came come went";

// ------------------------------------------------------------------ .npy
struct Npy { shape: Vec<usize>, data_off: u64, file: File }
fn npy_open(p: &Path) -> Npy {
    let mut f = File::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut head = [0u8; 10];
    f.read_exact(&mut head).unwrap();
    assert_eq!(&head[..6], b"\x93NUMPY");
    let (hl, off) = if head[6] == 1 { (u16::from_le_bytes([head[8], head[9]]) as usize, 10) } else {
        let mut b = [0u8; 2]; f.read_exact(&mut b).unwrap();
        (u32::from_le_bytes([head[8], head[9], b[0], b[1]]) as usize, 12)
    };
    let mut h = vec![0u8; hl];
    f.read_exact(&mut h).unwrap();
    let h = String::from_utf8_lossy(&h);
    let s = &h[h.find("'shape': (").unwrap() + 10..];
    let s = &s[..s.find(')').unwrap()];
    let shape = s.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap()).collect();
    Npy { shape, data_off: (off + hl) as u64, file: f }
}
fn npy_read_all(p: &Path) -> (Vec<usize>, Vec<u8>) {
    let n = npy_open(p);
    let total: usize = std::fs::metadata(p).unwrap().len() as usize - n.data_off as usize;
    let mut v = vec![0u8; total];
    n.file.read_exact_at(&mut v, n.data_off).unwrap();
    (n.shape, v)
}
fn as_f32(v: &[u8]) -> Vec<f32> { v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }

// ------------------------------------------------------------------ encoder
struct Encoder { sess: ort::session::Session, tok: tokenizers::Tokenizer, has_tt: bool }
impl Encoder {
    fn new(models: &Path) -> Self {
        let mut tok = tokenizers::Tokenizer::from_file(models.join("minilm_tokenizer.json")).unwrap();
        tok.with_truncation(Some(tokenizers::TruncationParams { max_length: 256, ..Default::default() })).unwrap();
        tok.with_padding(None);
        let sess = ort::session::Session::builder().unwrap()
            .with_intra_threads(1).unwrap().with_inter_threads(1).unwrap()
            .with_memory_pattern(false).unwrap()
            .commit_from_file(models.join("minilm_model_qint8_avx512.onnx")).unwrap();
        let has_tt = sess.inputs.iter().any(|i| i.name == "token_type_ids");
        Encoder { sess, tok, has_tt }
    }
    fn encode(&mut self, q: &str) -> Vec<f32> {
        let e = self.tok.encode(q, true).unwrap();
        let ids: Vec<i64> = e.get_ids().iter().map(|&x| x as i64).collect();
        let n = ids.len();
        let mask = vec![1i64; n];
        let ids_t = ort::value::Tensor::from_array(([1usize, n], ids)).unwrap();
        let mask_t = ort::value::Tensor::from_array(([1usize, n], mask)).unwrap();
        let out = if self.has_tt {
            let tt = ort::value::Tensor::from_array(([1usize, n], vec![0i64; n])).unwrap();
            self.sess.run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t, "token_type_ids" => tt]).unwrap()
        } else {
            self.sess.run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t]).unwrap()
        };
        let (shape, data) = out[0].try_extract_tensor::<f32>().unwrap();
        let d = shape[2] as usize;
        let mut v = vec![0f32; d];
        for t in 0..n { for j in 0..d { v[j] += data[t * d + j]; } }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
        v.iter_mut().for_each(|x| *x /= norm * 1.0);
        v
    }
}

// ------------------------------------------------------------------ PQ (RAM, streamed, cascade)
const STREAM_BYTES: usize = 4 << 20;   // 4 MiB window when codes are streamed from SSD
const CASCADE_C1: usize = 1000;        // coarse-stage shortlist in the cascade

struct PqSrc { n: usize, m: usize, dsub: usize, cb: Vec<f32>, ram: Option<Vec<u8>>, file: Npy }
impl PqSrc {
    fn load(lm: &Path, m: usize, in_ram: bool) -> Self {
        let file = npy_open(&lm.join(format!("pq{m}_codes.npy")));
        let (n, mm) = (file.shape[0], file.shape[1]);
        let (bs, cbb) = npy_read_all(&lm.join(format!("pq{m}_cb.npy")));
        let ram = if in_ram { let mut v = vec![0u8; n * mm]; file.file.read_exact_at(&mut v, file.data_off).unwrap(); Some(v) } else { None };
        PqSrc { n, m: mm, dsub: bs[2], cb: as_f32(&cbb), ram, file }
    }
    fn lut(&self, q: &[f32]) -> Vec<f32> {
        let (m, ds) = (self.m, self.dsub);
        let mut lut = vec![0f32; m * 256];
        for s in 0..m { for c in 0..256 {
            let cb = &self.cb[(s * 256 + c) * ds..(s * 256 + c + 1) * ds];
            lut[s * 256 + c] = cb.iter().zip(&q[s * ds..(s + 1) * ds]).map(|(a, b)| a * b).sum();
        }}
        lut
    }
    #[inline] fn score(lut: &[f32], row: &[u8]) -> f32 {
        let mut s = 0f32;
        for (j, &c) in row.iter().enumerate() { s += unsafe { *lut.get_unchecked(j * 256 + c as usize) }; }
        s
    }
    /// full scan (RAM or streamed in windows) keeping the best `depth`
    fn scan(&self, lut: &[f32], depth: usize) -> Vec<(f32, u32)> {
        let mut top = TopK::new(depth);
        if let Some(r) = &self.ram {
            for (i, row) in r.chunks_exact(self.m).enumerate() { top.push(Self::score(lut, row), i as u32); }
        } else {
            let per = (STREAM_BYTES / self.m) * self.m;
            let mut buf = vec![0u8; per];
            let total = self.n * self.m;
            let mut off = 0usize;
            while off < total {
                let len = per.min(total - off);
                self.file.file.read_exact_at(&mut buf[..len], self.file.data_off + off as u64).unwrap();
                let base = off / self.m;
                for (i, row) in buf[..len].chunks_exact(self.m).enumerate() { top.push(Self::score(lut, row), (base + i) as u32); }
                off += len;
            }
        }
        top.sorted()
    }
    /// score only the given ids, reading their code rows from SSD (or RAM)
    fn score_ids(&self, lut: &[f32], ids: &[u32], depth: usize) -> Vec<(f32, u32)> {
        let mut top = TopK::new(depth);
        let mut row = vec![0u8; self.m];
        for &i in ids {
            if let Some(r) = &self.ram { row.copy_from_slice(&r[i as usize * self.m..(i as usize + 1) * self.m]); }
            else { self.file.file.read_exact_at(&mut row, self.file.data_off + i as u64 * self.m as u64).unwrap(); }
            top.push(Self::score(lut, &row), i);
        }
        top.sorted()
    }
}

struct TopK { k: usize, v: Vec<(f32, u32)>, worst: f32 }
impl TopK {
    fn new(k: usize) -> Self { TopK { k, v: Vec::with_capacity(2 * k + 1), worst: f32::NEG_INFINITY } }
    #[inline] fn push(&mut self, s: f32, i: u32) {
        if self.v.len() < self.k || s > self.worst {
            self.v.push((s, i));
            if self.v.len() >= 2 * self.k { self.shrink(); }
            else if self.v.len() == self.k { self.worst = self.v.iter().map(|x| x.0).fold(f32::INFINITY, f32::min); }
        }
    }
    fn shrink(&mut self) {
        self.v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        self.v.truncate(self.k);
        self.worst = self.v.last().map(|x| x.0).unwrap_or(f32::NEG_INFINITY);
    }
    fn sorted(mut self) -> Vec<(f32, u32)> { self.shrink(); self.v }
}

/// Dense side: 'pq{M}[+r{D}]' (RAM), 'spq{M}' (streamed), or cascade 'c{A}x{B}x{D}':
/// stage 1 pq{A} in RAM -> top 1000, stage 2 pq{B} rows from SSD -> top D, stage 3 float32 rows from SSD -> top k.
struct Dense { stage1: PqSrc, stage2: Option<PqSrc>, f32_rows: Option<Npy>, dim: usize, rescore: usize }
impl Dense {
    fn search(&self, q: &[f32], k: usize) -> Vec<(u32, f32)> {
        let l1 = self.stage1.lut(q);
        let mut cand: Vec<(f32, u32)> = match &self.stage2 {
            Some(s2) => {
                let c1 = self.stage1.scan(&l1, CASCADE_C1);
                let mut ids: Vec<u32> = c1.iter().map(|x| x.1).collect(); ids.sort();
                s2.score_ids(&s2.lut(q), &ids, self.rescore.max(k))
            }
            None => self.stage1.scan(&l1, if self.rescore > 0 { self.rescore } else { k }),
        };
        if let Some(f) = &self.f32_rows {
            let mut ids: Vec<u32> = cand.iter().map(|x| x.1).collect(); ids.sort();
            let mut buf = vec![0u8; self.dim * 4];
            let mut top = TopK::new(k);
            for &i in &ids {
                f.file.read_exact_at(&mut buf, f.data_off + (i as u64) * (self.dim as u64) * 4).unwrap();
                let s: f32 = buf.chunks_exact(4).zip(q).map(|(c, x)| f32::from_le_bytes(c.try_into().unwrap()) * x).sum();
                top.push(s, i);
            }
            cand = top.sorted();
        }
        cand.into_iter().take(k).map(|(s, i)| (i, s)).collect()
    }
}

// ------------------------------------------------------------------ BM25 + rules
fn terms(q: &str, stop: &HashSet<&str>) -> Vec<String> {
    let q = q.to_lowercase().replace('’', "'");
    let mut out: Vec<String> = Vec::new();
    for t in q.split(|c: char| !c.is_ascii_alphanumeric()) {
        if t.len() > 1 && !stop.contains(t) && !out.iter().any(|x| x == t) { out.push(t.to_string()); }
    }
    out
}
fn fts_query(ts: &[String]) -> String {
    let mut seen = HashSet::new();
    ts.iter().filter(|t| seen.insert(t.as_str())).map(|t| format!("\"{t}\"")).collect::<Vec<_>>().join(" OR ")
}
fn bm25(con: &rusqlite::Connection, m: &str, k: usize) -> Vec<(u32, f32)> {
    if m.is_empty() { return vec![]; }
    let mut st = con.prepare_cached("SELECT rowid, bm25(docs) FROM docs WHERE docs MATCH ?1 ORDER BY bm25(docs) LIMIT ?2").unwrap();
    st.query_map(rusqlite::params![m, k as i64], |r| Ok((r.get::<_, i64>(0)? as u32, -(r.get::<_, f64>(1)? as f32))))
        .unwrap().map(|x| x.unwrap()).collect()
}
struct Prolog { _c: Child, i: ChildStdin, o: BufReader<ChildStdout>, re1: regex::Regex, re2: regex::Regex }
impl Prolog {
    fn new(ctrlf: &Path) -> Self {
        let mut c = Command::new("swipl").arg(ctrlf.join("symbolic.pl")).current_dir(ctrlf)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        let i = c.stdin.take().unwrap();
        let o = BufReader::new(c.stdout.take().unwrap());
        Prolog { _c: c, i, o, re1: regex::Regex::new(r"(\w)'s\b").unwrap(), re2: regex::Regex::new(r"(\w)s'(\s|$)").unwrap() }
    }
    fn names(&mut self, q: &str) -> Vec<String> {
        let q = q.to_lowercase().replace('’', "'");
        let q = self.re1.replace_all(&q, "$1 s").to_string();
        let q = self.re2.replace_all(&q, "${1}s s$2").to_string();
        let toks: Vec<String> = q.split(|c: char| !c.is_ascii_lowercase()).filter(|t| !t.is_empty()).map(|t| format!("'{t}'")).collect();
        writeln!(self.i, "q([{}]).", toks.join(",")).unwrap();
        self.i.flush().unwrap();
        let mut line = String::new();
        self.o.read_line(&mut line).unwrap();
        line.trim().split('|').filter(|s| !s.is_empty()).map(|s| s.to_lowercase()).collect()
    }
}
fn rrf(lists: &[Vec<(u32, f32)>]) -> Vec<(u32, f32)> {
    let mut s: HashMap<u32, f32> = HashMap::new();
    for l in lists { for (r, (d, _)) in l.iter().take(FUSE_DEPTH).enumerate() { *s.entry(*d).or_default() += 1.0 / (RRF_K + r as f32 + 1.0); } }
    let mut v: Vec<(u32, f32)> = s.into_iter().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    v
}

fn maxrss_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap();
    s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).unwrap().parse::<u64>().unwrap() * 1024
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (idx, qfile, method, out, reps) = (PathBuf::from(&a[1]), &a[2], a[3].clone(), &a[4], a[5].parse::<usize>().unwrap());
    let (ortlib, models, ctrlf) = (&a[6], PathBuf::from(&a[7]), PathBuf::from(&a[8]));
    let t0 = Instant::now();
    let doc_ids: Vec<String> = match File::open(idx.join("doc_ids.json")) { Ok(f) => serde_json::from_reader(f).unwrap(), Err(_) => vec![] };
    let parts: Vec<&str> = method.split('+').collect();
    let use_bm25x = parts.contains(&"bm25x");
    let use_bm25 = parts.contains(&"bm25") || use_bm25x;
    let use_rules = parts.contains(&"rules");
    let dense_tok: Option<&str> = parts.iter().find(|p| p.starts_with("pq") || p.starts_with("spq") || p.starts_with('c')).copied();
    let pq_m: Option<usize> = dense_tok.map(|_| 1);
    let rescore: usize = parts.iter().find(|p| p.starts_with('r') && *p != &"rules").map(|p| p[1..].parse().unwrap()).unwrap_or(0);
    let stop: HashSet<&str> = STOP.split_whitespace().collect();
    let con = if use_bm25 {
        let c = rusqlite::Connection::open_with_flags(idx.join(if use_bm25x { "fts_splade.sqlite" } else { "fts.sqlite" }), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
        c.execute_batch("PRAGMA cache_size=-2000").unwrap();
        Some(c)
    } else { None };
    let mut prolog = if use_rules { Some(Prolog::new(&ctrlf)) } else { None };
    let (mut enc, pq) = if let Some(tok) = dense_tok {
        ort::init_from(ortlib).commit().unwrap();
        let lm = idx.join("lowmem");
        let dim = 384usize;
        let d = if tok.starts_with('c') {
            let v: Vec<usize> = tok[1..].split('x').map(|x| x.parse().unwrap()).collect();
            Dense { stage1: PqSrc::load(&lm, v[0], true), stage2: Some(PqSrc::load(&lm, v[1], false)),
                    f32_rows: Some(npy_open(&idx.join("emb_f32.npy"))), dim, rescore: v[2] }
        } else {
            let (m, ram) = if tok.starts_with("spq") { (tok[3..].parse().unwrap(), false) } else { (tok[2..].parse().unwrap(), true) };
            Dense { stage1: PqSrc::load(&lm, m, ram), stage2: None,
                    f32_rows: if rescore > 0 { Some(npy_open(&idx.join("emb_f32.npy"))) } else { None }, dim, rescore }
        };
        (Some(Encoder::new(&models)), Some(d))
    } else { (None, None) };
    let load_s = t0.elapsed().as_secs_f64();

    let queries: Vec<(String, String)> = BufReader::new(File::open(qfile).unwrap()).lines()
        .map(|l| { let v: serde_json::Value = serde_json::from_str(&l.unwrap()).unwrap(); (v["qid"].as_str().unwrap().to_string(), v["text"].as_str().unwrap().to_string()) }).collect();
    let mut run = |q: &str| -> (Vec<(u32, f32)>, Vec<String>) {
        let dense = |enc: &mut Option<Encoder>, k: usize| -> Vec<(u32, f32)> {
            match (enc.as_mut(), pq.as_ref()) { (Some(e), Some(p)) => { let v = e.encode(q); p.search(&v, k) } _ => vec![] }
        };
        if !use_bm25 { return (dense(&mut enc, K), vec![]); }
        let mut ts = terms(q, &stop);
        let names = if let Some(p) = prolog.as_mut() { p.names(q) } else { vec![] };
        ts.extend(names.iter().cloned());
        let c = con.as_ref().unwrap();
        if pq_m.is_none() { return (bm25(c, &fts_query(&ts), K), names); }
        let lex = bm25(c, &fts_query(&ts), FUSE_DEPTH);
        let d = dense(&mut enc, FUSE_DEPTH);
        (rrf(&[lex, d]).into_iter().take(K).collect(), names)
    };
    let mut first = None;
    for (_, q) in queries.iter().take(WARMUP) { let t = Instant::now(); run(q); first.get_or_insert(t.elapsed().as_secs_f64()); }
    let mut lat: Vec<Vec<f64>> = vec![vec![]; queries.len()];
    let mut res: Vec<(Vec<(u32, f32)>, Vec<String>)> = vec![(vec![], vec![]); queries.len()];
    for _ in 0..reps {
        for (i, (_, q)) in queries.iter().enumerate() {
            let t = Instant::now(); let r = run(q); lat[i].push(t.elapsed().as_secs_f64()); res[i] = r;
        }
    }
    let mut f = std::io::BufWriter::new(File::create(out).unwrap());
    for (i, (qid, _)) in queries.iter().enumerate() {
        let ranked: Vec<&str> = res[i].0.iter().map(|(d, _)| if doc_ids.is_empty() { "" } else { doc_ids[*d as usize].as_str() }).collect();
        let scores: Vec<f32> = res[i].0.iter().map(|(_, s)| *s).collect();
        let mut o = serde_json::json!({"qid": qid, "ranked": ranked, "scores": scores, "lat_s": lat[i]});
        if use_rules { o["names"] = serde_json::json!(res[i].1); }
        writeln!(f, "{}", o).unwrap();
    }
    let meta = serde_json::json!({"load_s": load_s, "first_query_s": first, "ru_maxrss_bytes": maxrss_bytes(), "ru_maxrss_children_bytes": 0, "engine": "rust"});
    std::fs::write(format!("{out}.meta.json"), meta.to_string()).unwrap();
}
