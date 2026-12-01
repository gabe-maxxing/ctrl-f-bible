//! ctrlf-scan: generate synthetic vector codes and scan them from SSD or RAM.
//!
//!   ctrlf-scan gen  <dir> <n> <dim> <seed> <write_f32:0|1>
//!   ctrlf-scan scan <dir> <bin1|sq4|f32> <stream|ram> <portable|popcnt|avx512> <nq> <k>
//!
//! No external crates: generation uses xorshift + Box-Muller; streaming uses buffered reads.
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

const CHUNK_BYTES: usize = 32 << 20; // 32 MiB streaming window

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { let mut x = self.0; x ^= x << 13; x ^= x >> 7; x ^= x << 17; self.0 = x; x }
    fn unif(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    fn gauss(&mut self) -> f32 {
        let (u, v) = (self.unif().max(1e-300), self.unif());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

const SQ_LO: f32 = -2.5;
const SQ_HI: f32 = 2.5;
fn sq_centroid(c: u8) -> f32 { SQ_LO + (c as f32 + 0.5) * (SQ_HI - SQ_LO) / 16.0 }
fn sq_code(x: f32) -> u8 { (((x - SQ_LO) / (SQ_HI - SQ_LO) * 16.0).floor() as i32).clamp(0, 15) as u8 }

fn gen(dir: &Path, n: usize, dim: usize, seed: u64, write_f32: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let mut b1 = BufWriter::with_capacity(8 << 20, File::create(dir.join("bin1.codes")).unwrap());
    let mut s4 = BufWriter::with_capacity(8 << 20, File::create(dir.join("sq4.codes")).unwrap());
    let mut f32w = if write_f32 { Some(BufWriter::with_capacity(8 << 20, File::create(dir.join("f32.vec")).unwrap())) } else { None };
    let mut rng = Rng(seed | 1);
    let mut v = vec![0f32; dim];
    let mut bits = vec![0u8; dim / 8];
    let mut nib = vec![0u8; dim / 2];
    for _ in 0..n {
        for x in v.iter_mut() { *x = rng.gauss(); }
        bits.iter_mut().for_each(|b| *b = 0);
        for (d, &x) in v.iter().enumerate() { if x > 0.0 { bits[d / 8] |= 0x80 >> (d % 8); } }
        for d in (0..dim).step_by(2) { nib[d / 2] = sq_code(v[d]) | (sq_code(v[d + 1]) << 4); }
        b1.write_all(&bits).unwrap();
        s4.write_all(&nib).unwrap();
        if let Some(w) = f32w.as_mut() { for x in &v { w.write_all(&x.to_le_bytes()).unwrap(); } }
    }
    let mut q = BufWriter::new(File::create(dir.join("queries.f32")).unwrap());
    let mut qr = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    for _ in 0..1000 * dim { q.write_all(&qr.gauss().to_le_bytes()).unwrap(); }
    std::fs::write(dir.join("meta.txt"), format!("{n} {dim}\n")).unwrap();
}

// ---------------------------------------------------------------- Hamming kernels
fn ham_portable(a: &[u64], b: &[u64]) -> u32 {
    // built for the baseline x86-64 target: count_ones lowers to a bit-twiddling sequence, not POPCNT
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

#[target_feature(enable = "popcnt")]
unsafe fn ham_popcnt(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn ham_avx512(a: &[u64], b: &[u64]) -> u32 {
    // explicit hand-written kernel: 512-bit XOR + VPOPCNTQ + horizontal add
    use std::arch::x86_64::*;
    let mut acc = _mm512_setzero_si512();
    let n = a.len() / 8 * 8;
    let mut i = 0;
    while i < n {
        let x = _mm512_loadu_si512(a.as_ptr().add(i) as *const _);
        let y = _mm512_loadu_si512(b.as_ptr().add(i) as *const _);
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(x, y)));
        i += 8;
    }
    let mut s = _mm512_reduce_add_epi64(acc) as u32;
    while i < a.len() { s += (a[i] ^ b[i]).count_ones(); i += 1; }
    s
}

// top-k keeping smallest (score, idx); for similarity we negate
struct TopK { k: usize, h: BinaryHeap<(i64, u64)> }
impl TopK {
    fn new(k: usize) -> Self { TopK { k, h: BinaryHeap::with_capacity(k + 1) } }
    #[inline] fn push(&mut self, s: i64, i: u64) {
        if self.h.len() < self.k { self.h.push((s, i)); }
        else if (s, i) < *self.h.peek().unwrap() { self.h.pop(); self.h.push((s, i)); }
    }
    fn sorted(self) -> Vec<(i64, u64)> { let mut v = self.h.into_vec(); v.sort(); v }
}

fn read_meta(dir: &Path) -> (usize, usize) {
    let s = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    let mut it = s.split_whitespace().map(|x| x.parse::<usize>().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

fn read_queries(dir: &Path, nq: usize, dim: usize) -> Vec<Vec<f32>> {
    let mut buf = vec![0u8; nq * dim * 4];
    File::open(dir.join("queries.f32")).unwrap().read_exact(&mut buf).unwrap();
    buf.chunks_exact(dim * 4).map(|c| c.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()).collect()
}

/// Iterate over the file in records, either streaming 32 MiB windows or from one RAM buffer.
fn for_each_chunk(path: &Path, rec: usize, ram: Option<&[u8]>, mut f: impl FnMut(u64, &[u8])) {
    if let Some(all) = ram { f(0, all); return; }
    let mut file = File::open(path).unwrap();
    let per = (CHUNK_BYTES / rec).max(1) * rec;
    let mut buf = vec![0u8; per];
    let mut base = 0u64;
    loop {
        let mut got = 0;
        while got < per { let r = file.read(&mut buf[got..]).unwrap(); if r == 0 { break; } got += r; }
        if got == 0 { break; }
        f(base, &buf[..got]);
        base += (got / rec) as u64;
        if got < per { break; }
    }
}

fn scan(dir: &Path, kind: &str, mode: &str, kernel: &str, nq: usize, k: usize) {
    let (n, dim) = read_meta(dir);
    let (file, rec) = match kind { "bin1" => ("bin1.codes", dim / 8), "sq4" => ("sq4.codes", dim / 2), "f32" => ("f32.vec", dim * 4), _ => panic!() };
    let path = dir.join(file);
    let t_load = Instant::now();
    let ram: Option<Vec<u8>> = if mode == "ram" { Some(std::fs::read(&path).unwrap()) } else { None };
    let load_s = t_load.elapsed().as_secs_f64();
    let qs = read_queries(dir, nq, dim);
    let words = dim / 64;
    let mut lat = Vec::new();
    let mut checksum: u64 = 0;
    for q in &qs {
        let t = Instant::now();
        let mut top = TopK::new(k);
        match kind {
            "bin1" => {
                // query packed exactly like the codes (MSB-first per byte, little-endian words)
                let qbytes: Vec<u8> = (0..dim / 8).map(|j| { let mut b = 0u8; for t in 0..8 { if q[j * 8 + t] > 0.0 { b |= 0x80 >> t; } } b }).collect();
                let qw: Vec<u64> = qbytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
                for_each_chunk(&path, rec, ram.as_deref(), |base, buf| {
                    let mut cw = vec![0u64; words];
                    for (j, r) in buf.chunks_exact(rec).enumerate() {
                        for (w, c) in cw.iter_mut().zip(r.chunks_exact(8)) { *w = u64::from_le_bytes(c.try_into().unwrap()); }
                        let h = match kernel {
                            "portable" => ham_portable(&cw, &qw),
                            "popcnt" => unsafe { ham_popcnt(&cw, &qw) },
                            "avx512" => unsafe { ham_avx512(&cw, &qw) },
                            _ => panic!(),
                        };
                        top.push(h as i64, base + j as u64);
                    }
                });
            }
            "sq4" => {
                // per-byte LUT: two dims per byte -> 256 partial scores (asymmetric distance)
                let mut lut = vec![0f32; dim / 2 * 256];
                for p in 0..dim / 2 {
                    for byte in 0..256usize {
                        let (lo, hi) = ((byte & 15) as u8, (byte >> 4) as u8);
                        lut[p * 256 + byte] = q[2 * p] * sq_centroid(lo) + q[2 * p + 1] * sq_centroid(hi);
                    }
                }
                for_each_chunk(&path, rec, ram.as_deref(), |base, buf| {
                    for (j, r) in buf.chunks_exact(rec).enumerate() {
                        let mut s = 0f32;
                        for (p, &b) in r.iter().enumerate() { s += unsafe { *lut.get_unchecked(p * 256 + b as usize) }; }
                        top.push(-(s * 1e4) as i64, base + j as u64);
                    }
                });
            }
            "f32" => {
                for_each_chunk(&path, rec, ram.as_deref(), |base, buf| {
                    for (j, r) in buf.chunks_exact(rec).enumerate() {
                        let mut s = 0f32;
                        for (x, c) in q.iter().zip(r.chunks_exact(4)) { s += x * f32::from_le_bytes(c.try_into().unwrap()); }
                        top.push(-(s * 1e4) as i64, base + j as u64);
                    }
                });
            }
            _ => panic!(),
        }
        lat.push(t.elapsed().as_secs_f64());
        for (s, i) in top.sorted() { checksum = checksum.wrapping_mul(1_000_003).wrapping_add(i ^ (s as u64)); }
    }
    let mut sl = lat.clone();
    sl.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |x: f64| sl[((sl.len() as f64 - 1.0) * x).round() as usize];
    let bytes = (n * rec) as f64;
    println!("{{\"kind\":\"{kind}\",\"mode\":\"{mode}\",\"kernel\":\"{kernel}\",\"n\":{n},\"dim\":{dim},\"nq\":{nq},\"k\":{k},\"index_bytes\":{},\"load_s\":{load_s:.4},\"p50_s\":{:.5},\"p95_s\":{:.5},\"mean_s\":{:.5},\"gb_per_s_mean\":{:.3},\"checksum\":\"{checksum:016x}\",\"lat_s\":{:?}}}",
        n * rec, p(0.5), p(0.95), lat.iter().sum::<f64>() / lat.len() as f64, bytes / 1e9 / (lat.iter().sum::<f64>() / lat.len() as f64), lat);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("gen") => gen(Path::new(&a[2]), a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap(), a[6] == "1"),
        Some("scan") => scan(Path::new(&a[2]), &a[3], &a[4], &a[5], a[6].parse().unwrap(), a[7].parse().unwrap()),
        _ => eprintln!("usage: see source header"),
    }
}
