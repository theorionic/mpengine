//! Minimal zero-copy reader for Flax's msgpack parameter files
//! (`flax.serialization.msgpack_serialize`): nested maps of arrays, each
//! array an ext value (code 1) holding `(shape, dtype name, raw bytes)`, and
//! arrays over 1 GiB split into `__msgpack_chunked_array__` maps.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;

#[derive(Debug)]
pub enum Value<'a> {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'a str),
    Bin(&'a [u8]),
    Array(Vec<Value<'a>>),
    Map(Vec<(Value<'a>, Value<'a>)>),
    Ext(i8, &'a [u8]),
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).context("msgpack: truncated")?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn uint(&mut self, n: usize) -> Result<u64> {
        Ok(self.take(n)?.iter().fold(0u64, |a, &b| (a << 8) | b as u64))
    }
    fn value(&mut self) -> Result<Value<'a>> {
        let b = self.take(1)?[0];
        Ok(match b {
            0x00..=0x7f => Value::Int(b as i64),
            0x80..=0x8f => self.map((b & 0x0f) as usize)?,
            0x90..=0x9f => self.array((b & 0x0f) as usize)?,
            0xa0..=0xbf => self.str((b & 0x1f) as usize)?,
            0xc0 => Value::Nil,
            0xc2 => Value::Bool(false),
            0xc3 => Value::Bool(true),
            0xc4 | 0xc5 | 0xc6 => {
                let n = self.uint(1 << (b - 0xc4))? as usize;
                Value::Bin(self.take(n)?)
            }
            0xc7 | 0xc8 | 0xc9 => {
                let n = self.uint(1 << (b - 0xc7))? as usize;
                let t = self.take(1)?[0] as i8;
                Value::Ext(t, self.take(n)?)
            }
            0xca => Value::Float(f32::from_bits(self.uint(4)? as u32) as f64),
            0xcb => Value::Float(f64::from_bits(self.uint(8)?)),
            0xcc..=0xcf => Value::Int(self.uint(1 << (b - 0xcc))? as i64),
            0xd0 => Value::Int(self.take(1)?[0] as i8 as i64),
            0xd1 => Value::Int(self.uint(2)? as u16 as i16 as i64),
            0xd2 => Value::Int(self.uint(4)? as u32 as i32 as i64),
            0xd3 => Value::Int(self.uint(8)? as i64),
            0xd4..=0xd8 => {
                let t = self.take(1)?[0] as i8;
                Value::Ext(t, self.take(1 << (b - 0xd4))?)
            }
            0xd9 | 0xda | 0xdb => {
                let n = self.uint(1 << (b - 0xd9))? as usize;
                self.str(n)?
            }
            0xdc | 0xdd => {
                let n = self.uint(2 << (b - 0xdc))? as usize;
                self.array(n)?
            }
            0xde | 0xdf => {
                let n = self.uint(2 << (b - 0xde))? as usize;
                self.map(n)?
            }
            0xe0..=0xff => Value::Int(b as i8 as i64),
            0xc1 => bail!("msgpack: reserved byte 0xc1 at {}", self.pos - 1),
        })
    }
    fn str(&mut self, n: usize) -> Result<Value<'a>> {
        Ok(Value::Str(std::str::from_utf8(self.take(n)?)?))
    }
    fn array(&mut self, n: usize) -> Result<Value<'a>> {
        (0..n).map(|_| self.value()).collect::<Result<_>>().map(Value::Array)
    }
    fn map(&mut self, n: usize) -> Result<Value<'a>> {
        (0..n).map(|_| Ok((self.value()?, self.value()?))).collect::<Result<_>>().map(Value::Map)
    }
}

pub fn parse(buf: &[u8]) -> Result<Value<'_>> {
    Reader { buf, pos: 0 }.value()
}

/// One array of the parameter tree. `parts` borrow the file: one, or one
/// per chunk when Flax chunked the array (over 1 GiB), so a table larger
/// than RAM is never copied whole.
pub struct Array<'a> {
    pub shape: Vec<usize>,
    pub dtype: String,
    parts: Vec<std::borrow::Cow<'a, [u8]>>,
}

impl Array<'_> {
    /// `len` raw bytes from byte `start` of the array, copied only when they cross a chunk boundary.
    pub fn bytes(&self, mut start: usize, mut len: usize) -> std::borrow::Cow<'_, [u8]> {
        let mut joined = Vec::new();
        for p in &self.parts {
            if start >= p.len() {
                start -= p.len();
                continue;
            }
            let take = len.min(p.len() - start);
            if joined.is_empty() && take == len {
                return std::borrow::Cow::Borrowed(&p[start..start + len]);
            }
            joined.extend_from_slice(&p[start..start + take]);
            (start, len) = (0, len - take);
            if len == 0 {
                break;
            }
        }
        assert!(len == 0, "array read past its end");
        std::borrow::Cow::Owned(joined)
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// The values as f32 (float32, bfloat16 and float16 arrays).
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        decode_f32(&self.dtype, &self.bytes(0, self.parts.iter().map(|p| p.len()).sum()))
    }
    pub fn itemsize(&self) -> Result<usize> {
        itemsize(&self.dtype)
    }
}

/// Raw little-endian float32 / bfloat16 / float16 bytes as f32.
pub fn decode_f32(dtype: &str, d: &[u8]) -> Result<Vec<f32>> {
    {
        Ok(match dtype {
            "float32" => d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            "bfloat16" => d.chunks_exact(2).map(|c| crate::kernels::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            "float16" => d.chunks_exact(2).map(|c| crate::kernels::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            t => bail!("unsupported dtype {t}"),
        })
    }
}

fn itemsize(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "float32" | "int32" | "uint32" => 4,
        "bfloat16" | "float16" | "int16" => 2,
        "float64" | "int64" => 8,
        "bool" | "int8" | "uint8" => 1,
        t => bail!("unsupported dtype {t}"),
    })
}

fn ndarray<'a>(payload: &'a [u8]) -> Result<Array<'a>> {
    let Value::Array(parts) = parse(payload)? else { bail!("ndarray ext: not a tuple") };
    let [Value::Array(shape), Value::Str(dtype), Value::Bin(data)] = &parts[..] else {
        bail!("ndarray ext: expected (shape, dtype, bytes)")
    };
    let shape = shape
        .iter()
        .map(|v| match v {
            Value::Int(i) => Ok(*i as usize),
            _ => bail!("ndarray ext: bad shape"),
        })
        .collect::<Result<Vec<_>>>()?;
    let a = Array { shape, dtype: dtype.to_string(), parts: vec![std::borrow::Cow::Borrowed(data)] };
    if a.numel() * itemsize(dtype)? != data.len() {
        bail!("ndarray ext: {} bytes for shape {:?} {}", data.len(), a.shape, a.dtype);
    }
    Ok(a)
}

fn key<'a>(v: &Value<'a>) -> Result<&'a str> {
    match v {
        Value::Str(s) => Ok(s),
        _ => bail!("non-string map key"),
    }
}

fn get<'b, 'a>(m: &'b [(Value<'a>, Value<'a>)], k: &str) -> Option<&'b Value<'a>> {
    m.iter().find(|(kk, _)| matches!(kk, Value::Str(s) if *s == k)).map(|(_, v)| v)
}

/// Flax stores tuples as maps {"0": .., "1": ..}.
fn tuple_items<'b, 'a>(v: &'b Value<'a>) -> Result<Vec<&'b Value<'a>>> {
    let Value::Map(m) = v else { bail!("expected a tuple map") };
    let mut items: Vec<(usize, &Value)> = m.iter().map(|(k, v)| Ok((key(k)?.parse::<usize>()?, v))).collect::<Result<_>>()?;
    items.sort_by_key(|(i, _)| *i);
    Ok(items.into_iter().map(|(_, v)| v).collect())
}

fn leaf<'a>(v: &Value<'a>) -> Result<Option<Array<'a>>> {
    match v {
        Value::Ext(1, p) => Ok(Some(ndarray(p)?)),
        // numpy scalar: (dtype name, bytes)
        Value::Ext(3, p) => {
            let Value::Array(parts) = parse(p)? else { bail!("npscalar ext") };
            let [Value::Str(dtype), Value::Bin(data)] = &parts[..] else { bail!("npscalar ext") };
            Ok(Some(Array { shape: vec![], dtype: dtype.to_string(), parts: vec![std::borrow::Cow::Borrowed(data)] }))
        }
        Value::Float(f) => Ok(Some(Array {
            shape: vec![],
            dtype: "float32".into(),
            parts: vec![std::borrow::Cow::Owned((*f as f32).to_le_bytes().to_vec())],
        })),
        Value::Map(m) if matches!(get(m, "__msgpack_chunked_array__"), Some(Value::Bool(true))) => {
            let shape = tuple_items(get(m, "shape").context("chunked array: no shape")?)?
                .into_iter()
                .map(|v| match v {
                    Value::Int(i) => Ok(*i as usize),
                    _ => bail!("chunked array: bad shape"),
                })
                .collect::<Result<Vec<_>>>()?;
            let mut parts = Vec::new();
            let mut dtype = String::new();
            for c in tuple_items(get(m, "chunks").context("chunked array: no chunks")?)? {
                let a = leaf(c)?.context("chunked array: bad chunk")?;
                dtype = a.dtype;
                parts.extend(a.parts);
            }
            Ok(Some(Array { shape, dtype, parts }))
        }
        _ => Ok(None),
    }
}

/// All arrays of a parameter tree, keyed by their path ("attn_0/query/kernel").
/// A training checkpoint ({"params", "opt_state", ..}) yields its params.
pub fn flatten<'a>(root: &Value<'a>) -> Result<BTreeMap<String, Array<'a>>> {
    let mut out = BTreeMap::new();
    let mut root = root;
    if let Value::Map(m) = root {
        if let (Some(p), Some(_)) = (get(m, "params"), get(m, "opt_state")) {
            root = p;
        }
    }
    fn walk<'a>(v: &Value<'a>, path: &str, out: &mut BTreeMap<String, Array<'a>>) -> Result<()> {
        if let Some(a) = leaf(v)? {
            out.insert(path.to_string(), a);
            return Ok(());
        }
        let Value::Map(m) = v else { bail!("{path}: unexpected value {v:?}") };
        for (k, v) in m {
            let k = key(k)?;
            let p = if path.is_empty() { k.to_string() } else { format!("{path}/{k}") };
            walk(v, &p, out)?;
        }
        Ok(())
    }
    walk(root, "", &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_cross_chunks() {
        let a = Array { shape: vec![7], dtype: "int8".into(), parts: vec![vec![0, 1, 2].into(), vec![3, 4, 5].into(), vec![6].into()] };
        for start in 0..7 {
            for len in 0..=7 - start {
                let want: Vec<u8> = (start..start + len).map(|x| x as u8).collect();
                assert_eq!(a.bytes(start, len).as_ref(), want, "{start} {len}");
            }
        }
    }
}
