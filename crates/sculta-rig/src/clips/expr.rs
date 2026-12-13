//! Time expressions of a clip recipe: JSON trees evaluated over an array of times into (n, 1) or (n, 3) values.
//!
//! A node is a number (constant scalar), a list of 3 numbers (constant vector) or an object with an `op`:
//! `keys` (eased spline through `[seconds, value]` keys), `add`/`mul` (`args`, a scalar broadcasts over a vector),
//! `neg`, `wave` (`period`, `phase`), `swell` (`period`), `gate` (`lo`, `hi`: 1 inside, else 0), `volume` (of a scalar `of`:
//! the volume-keeping scale `(s^-0.5, s, s^-0.5)`), `stack` (3 scalar `args` into a vector), `col` (`of`, `i`), `shift`
//! (`of` evaluated at `t - by`), `smoothstep` (`of`, `lo`, `hi`), `hops` (`arcs`: `[take-off, landing, height]` parabolas of
//! constant gravity into a vector `(0, y, 0)`), `time` (t itself), `gauss` (`centers`, `width`: the sum of bumps
//! `exp(-((t - c) / width)^2)`), `pow` (`of`, `p`: elementwise power), `clip` (`of`, `lo`, `hi`), `min` (`args`),
//! `sin`/`cos` (`of`, radians), `between` (`of`, `lo`, `hi`, optional `lo_open`/`hi_open`: 1 inside, else 0, as a numpy mask), `where` (`cond`, `a`, `b`:
//! `a` where `cond` is non-zero, else `b`) and `minjerk` (`of`, `keys`: piecewise minimum-jerk through `[time, value]`
//! keys, flat before the first and after the last, evaluated at the expression `of`).
use serde_json::Value;

/// n samples of d (1 or 3) components, row-major.
#[derive(Clone, Debug)]
pub struct Val {
    pub d: usize,
    pub v: Vec<f64>,
}

impl Val {
    pub fn zeros(n: usize, d: usize) -> Val {
        Val {
            d,
            v: vec![0.0; n * d],
        }
    }
    pub fn full(n: usize, d: usize, x: f64) -> Val {
        Val {
            d,
            v: vec![x; n * d],
        }
    }
    pub fn n(&self) -> usize {
        self.v.len() / self.d
    }
    pub fn row(&self, i: usize) -> &[f64] {
        &self.v[i * self.d..(i + 1) * self.d]
    }
    fn zip(&self, o: &Val, f: impl Fn(f64, f64) -> f64) -> Result<Val, String> {
        let d = self.d.max(o.d);
        if (self.d != d && self.d != 1) || (o.d != d && o.d != 1) {
            return Err(format!("cannot combine {} and {} components", self.d, o.d));
        }
        let n = self.n();
        let mut v = Vec::with_capacity(n * d);
        for i in 0..n {
            for c in 0..d {
                let a = self.v[i * self.d + if self.d == 1 { 0 } else { c }];
                let b = o.v[i * o.d + if o.d == 1 { 0 } else { c }];
                v.push(f(a, b));
            }
        }
        Ok(Val { d, v })
    }
}

/// An eased spline through (seconds, value) keys: flat at both ends and at every turn, smooth between and never
/// overshooting the keys (Blender's auto-clamped Bezier handles). Keys are `[seconds, scalar or vector]`.
pub struct Keys {
    d: usize,
    t: Vec<f64>,
    v: Vec<Vec<f64>>,
    m: Vec<Vec<f64>>,
}

impl Keys {
    pub fn parse(keys: &Value) -> Result<Keys, String> {
        let arr = keys.as_array().ok_or("keys: not a list")?;
        let mut ks: Vec<(f64, Vec<f64>)> = arr
            .iter()
            .map(|k| {
                let t = k
                    .get(0)
                    .and_then(Value::as_f64)
                    .ok_or("key without a time")?;
                let v = match k.get(1) {
                    Some(Value::Array(a)) => {
                        a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()
                    }
                    Some(x) => vec![x.as_f64().ok_or("key value is not a number")?],
                    None => return Err("key without a value".to_string()),
                };
                Ok((t, v))
            })
            .collect::<Result<_, String>>()?;
        if ks.is_empty() {
            return Err("keys: empty".into());
        }
        ks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if ks.windows(2).any(|w| w[1].0 <= w[0].0) {
            return Err(format!(
                "two keys at one time: {:?}",
                ks.iter().map(|k| k.0).collect::<Vec<_>>()
            ));
        }
        let d = ks[0].1.len();
        if d == 0 {
            return Err("keys: a key needs a value".into());
        }
        if ks.iter().any(|k| k.1.len() != d) {
            return Err("keys of mixed sizes".into());
        }
        let t: Vec<f64> = ks.iter().map(|k| k.0).collect();
        let v: Vec<Vec<f64>> = ks.into_iter().map(|k| k.1).collect();
        let mut m = vec![vec![0.0; d]; v.len()];
        for i in 1..v.len().saturating_sub(1) {
            for c in 0..d {
                let d0 = (v[i][c] - v[i - 1][c]) / (t[i] - t[i - 1]);
                let d1 = (v[i + 1][c] - v[i][c]) / (t[i + 1] - t[i]);
                let mid = (v[i + 1][c] - v[i - 1][c]) / (t[i + 1] - t[i - 1]);
                let limit = 3.0 * d0.abs().min(d1.abs());
                m[i][c] = if d0 * d1 > 0.0 {
                    sign(mid) * mid.abs().min(limit)
                } else {
                    0.0
                };
            }
        }
        Ok(Keys { d, t, v, m })
    }

    pub fn eval(&self, ts: &[f64]) -> Val {
        let mut out = Vec::with_capacity(ts.len() * self.d);
        if self.t.len() == 1 {
            for _ in ts {
                out.extend_from_slice(&self.v[0]);
            }
            return Val { d: self.d, v: out };
        }
        for &t in ts {
            // numpy: searchsorted(side='right') - 1, clipped to [0, len - 2]
            let i = self.t.partition_point(|&k| k <= t) as isize - 1;
            let i = i.clamp(0, self.t.len() as isize - 2) as usize;
            let h = self.t[i + 1] - self.t[i];
            let u = ((t - self.t[i]) / h).clamp(0.0, 1.0);
            let (u2, u3) = (u * u, u * u * u);
            for c in 0..self.d {
                out.push(
                    (2.0 * u3 - 3.0 * u2 + 1.0) * self.v[i][c]
                        + (u3 - 2.0 * u2 + u) * h * self.m[i][c]
                        + (3.0 * u2 - 2.0 * u3) * self.v[i + 1][c]
                        + (u3 - u2) * h * self.m[i + 1][c],
                );
            }
        }
        Val { d: self.d, v: out }
    }
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub fn smoothstep(x: f64, lo: f64, hi: f64) -> f64 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn num(e: &Value, k: &str) -> Result<f64, String> {
    e.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("expression needs a number '{k}'"))
}

fn sub<'a>(e: &'a Value, k: &str) -> Result<&'a Value, String> {
    e.get(k).ok_or_else(|| format!("expression needs '{k}'"))
}

/// Evaluate an expression tree at times `t` (seconds).
pub fn eval(e: &Value, t: &[f64]) -> Result<Val, String> {
    let n = t.len();
    match e {
        Value::Number(x) => Ok(Val::full(n, 1, x.as_f64().unwrap_or(f64::NAN))),
        Value::Array(a) => {
            let c: Vec<f64> = a
                .iter()
                .map(|x| x.as_f64().ok_or("constant vector with a non-number"))
                .collect::<Result<_, _>>()?;
            if c.len() != 3 {
                return Err("a constant vector has 3 numbers".into());
            }
            Ok(Val {
                d: 3,
                v: (0..n).flat_map(|_| c.iter().copied()).collect(),
            })
        }
        Value::Object(_) => {
            let op = e["op"].as_str().unwrap_or("keys");
            match op {
                "keys" => Ok(Keys::parse(sub(e, "keys")?)?.eval(t)),
                "add" | "mul" => {
                    let args = sub(e, "args")?.as_array().ok_or("args is not a list")?;
                    let mut it = args.iter();
                    let mut acc = eval(it.next().ok_or("empty args")?, t)?;
                    for a in it {
                        let b = eval(a, t)?;
                        acc = if op == "add" {
                            acc.zip(&b, |x, y| x + y)?
                        } else {
                            acc.zip(&b, |x, y| x * y)?
                        };
                    }
                    Ok(acc)
                }
                "neg" => {
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut().for_each(|x| *x = -*x);
                    Ok(a)
                }
                "wave" => {
                    let (p, ph) = (num(e, "period")?, e["phase"].as_f64().unwrap_or(0.0));
                    Ok(Val {
                        d: 1,
                        v: t.iter()
                            .map(|&x| (2.0 * std::f64::consts::PI * (x / p + ph)).sin())
                            .collect(),
                    })
                }
                "swell" => {
                    let p = num(e, "period")?;
                    Ok(Val {
                        d: 1,
                        v: t.iter()
                            .map(|&x| (1.0 - (2.0 * std::f64::consts::PI * x / p).cos()) / 2.0)
                            .collect(),
                    })
                }
                "gate" => {
                    let (lo, hi) = (num(e, "lo")?, num(e, "hi")?);
                    Ok(Val {
                        d: 1,
                        v: t.iter()
                            .map(|&x| if x >= lo && x <= hi { 1.0 } else { 0.0 })
                            .collect(),
                    })
                }
                "volume" => {
                    let a = eval(sub(e, "of")?, t)?;
                    if a.d != 1 {
                        return Err("volume takes a scalar".into());
                    }
                    Ok(Val {
                        d: 3,
                        v: a.v
                            .iter()
                            .flat_map(|&s| [s.powf(-0.5), s, s.powf(-0.5)])
                            .collect(),
                    })
                }
                "stack" => {
                    let args = sub(e, "args")?.as_array().ok_or("args is not a list")?;
                    if args.len() != 3 {
                        return Err("stack takes 3 scalars".into());
                    }
                    let cols = args
                        .iter()
                        .map(|a| eval(a, t))
                        .collect::<Result<Vec<_>, _>>()?;
                    if cols.iter().any(|c| c.d != 1) {
                        return Err("stack takes scalars".into());
                    }
                    Ok(Val {
                        d: 3,
                        v: (0..n)
                            .flat_map(|i| [cols[0].v[i], cols[1].v[i], cols[2].v[i]])
                            .collect(),
                    })
                }
                "col" => {
                    let a = eval(sub(e, "of")?, t)?;
                    let i = crate::fit::size(num(e, "i")?, "i")?;
                    if i >= a.d {
                        return Err("col out of range".into());
                    }
                    Ok(Val {
                        d: 1,
                        v: (0..n).map(|k| a.v[k * a.d + i]).collect(),
                    })
                }
                "shift" => {
                    let by = num(e, "by")?;
                    let ts: Vec<f64> = t.iter().map(|x| x - by).collect();
                    eval(sub(e, "of")?, &ts)
                }
                "time" => Ok(Val {
                    d: 1,
                    v: t.to_vec(),
                }),
                "gauss" => {
                    let w = num(e, "width")?;
                    let cs: Vec<f64> = sub(e, "centers")?
                        .as_array()
                        .ok_or("centers is not a list")?
                        .iter()
                        .map(|c| c.as_f64().ok_or("a center is a number"))
                        .collect::<Result<_, _>>()?;
                    Ok(Val {
                        d: 1,
                        v: t.iter()
                            .map(|&x| cs.iter().map(|c| (-((x - c) / w).powi(2)).exp()).sum())
                            .collect(),
                    })
                }
                "hops" => {
                    let arcs: Vec<[f64; 3]> = sub(e, "arcs")?
                        .as_array()
                        .ok_or("arcs is not a list")?
                        .iter()
                        .map(|a| {
                            let g = |i: usize| a.get(i).and_then(Value::as_f64);
                            match (g(0), g(1), g(2)) {
                                (Some(x), Some(y), Some(z)) => Ok([x, y, z]),
                                _ => Err("an arc is [take-off, landing, height]"),
                            }
                        })
                        .collect::<Result<_, _>>()?;
                    Ok(Val {
                        d: 3,
                        v: t.iter()
                            .flat_map(|&x| {
                                let y: f64 = arcs
                                    .iter()
                                    .map(|[t0, t1, h]| {
                                        let u = ((x - t0) / (t1 - t0)).clamp(0.0, 1.0);
                                        h * 4.0 * u * (1.0 - u)
                                    })
                                    .sum();
                                [0.0, y, 0.0]
                            })
                            .collect(),
                    })
                }
                "pow" => {
                    let p = num(e, "p")?;
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut().for_each(|x| *x = x.powf(p));
                    Ok(a)
                }
                "sin" | "cos" => {
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut()
                        .for_each(|x| *x = if op == "sin" { x.sin() } else { x.cos() });
                    Ok(a)
                }
                "clip" => {
                    let (lo, hi) = (num(e, "lo")?, num(e, "hi")?);
                    if lo > hi {
                        return Err(format!("clip: lo {lo} is above hi {hi}"));
                    }
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut().for_each(|x| *x = x.clamp(lo, hi));
                    Ok(a)
                }
                "min" => {
                    let args = sub(e, "args")?.as_array().ok_or("args is not a list")?;
                    let mut it = args.iter();
                    let mut acc = eval(it.next().ok_or("empty args")?, t)?;
                    for a in it {
                        acc = acc.zip(&eval(a, t)?, f64::min)?;
                    }
                    Ok(acc)
                }
                "between" => {
                    let (lo, hi) = (num(e, "lo")?, num(e, "hi")?);
                    let (lo_open, hi_open) = (
                        e["lo_open"].as_bool().unwrap_or(false),
                        e["hi_open"].as_bool().unwrap_or(false),
                    );
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut().for_each(|x| {
                        let above = if lo_open { *x > lo } else { *x >= lo };
                        let below = if hi_open { *x < hi } else { *x <= hi };
                        *x = if above && below { 1.0 } else { 0.0 };
                    });
                    Ok(a)
                }
                "where" => {
                    let c = eval(sub(e, "cond")?, t)?;
                    if c.d != 1 {
                        return Err("where: the condition is a scalar".into());
                    }
                    let (a, b) = (eval(sub(e, "a")?, t)?, eval(sub(e, "b")?, t)?);
                    let d = a.d.max(b.d);
                    if (a.d != d && a.d != 1) || (b.d != d && b.d != 1) {
                        return Err("where: branches of different sizes".into());
                    }
                    let pick =
                        |x: &Val, i: usize, k: usize| x.v[i * x.d + if x.d == 1 { 0 } else { k }];
                    Ok(Val {
                        d,
                        v: (0..n)
                            .flat_map(|i| {
                                let on = c.v[i] != 0.0;
                                (0..d).map(move |k| (on, i, k))
                            })
                            .map(|(on, i, k)| pick(if on { &a } else { &b }, i, k))
                            .collect(),
                    })
                }
                "minjerk" => {
                    let ks: Vec<(f64, f64)> = sub(e, "keys")?
                        .as_array()
                        .ok_or("minjerk keys is not a list")?
                        .iter()
                        .map(|k| {
                            match (
                                k.get(0).and_then(Value::as_f64),
                                k.get(1).and_then(Value::as_f64),
                            ) {
                                (Some(a), Some(b)) => Ok((a, b)),
                                _ => Err("a minjerk key is [time, number]"),
                            }
                        })
                        .collect::<Result<_, _>>()?;
                    if ks.is_empty() {
                        return Err("minjerk: no keys".into());
                    }
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut().for_each(|x| {
                        let at = *x;
                        let mut out = ks[0].1;
                        for w in ks.windows(2) {
                            let ((t0, v0), (t1, v1)) = (w[0], w[1]);
                            if at >= t0 && at <= t1 {
                                let tau = ((at - t0) / (t1 - t0)).clamp(0.0, 1.0);
                                out = v0
                                    + (v1 - v0)
                                        * (10.0 * tau.powi(3) - 15.0 * tau.powi(4)
                                            + 6.0 * tau.powi(5));
                            }
                        }
                        if at > ks[ks.len() - 1].0 {
                            out = ks[ks.len() - 1].1;
                        }
                        *x = out;
                    });
                    Ok(a)
                }
                "smoothstep" => {
                    let (lo, hi) = (num(e, "lo")?, num(e, "hi")?);
                    let mut a = eval(sub(e, "of")?, t)?;
                    a.v.iter_mut().for_each(|x| *x = smoothstep(*x, lo, hi));
                    Ok(a)
                }
                o => Err(format!("unknown expression op '{o}'")),
            }
        }
        _ => Err("bad expression".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn keys_hit_keys_and_stay_flat_outside() {
        let k = Keys::parse(&json!([[0, 0], [1, 1], [2, 0.5]])).unwrap();
        let v = k.eval(&[-1.0, 0.0, 1.0, 2.0, 5.0]);
        assert_eq!(v.v, vec![0.0, 0.0, 1.0, 0.5, 0.5]);
        // the middle key is a turn of the curve: no overshoot between 0 and 1
        let m = k.eval(&[0.3, 0.6, 0.9]);
        assert!(m.v.iter().all(|&x| (0.0..=1.0).contains(&x)));
        assert!(Keys::parse(&json!([[0, 0], [0, 1]])).is_err());
    }

    #[test]
    fn masks_clips_and_minimum_jerk() {
        let e = json!({"op":"where","cond":{"op":"between","of":{"op":"time"},"lo":1,"hi":2,"lo_open":true},
                       "a":{"op":"pow","of":4.0,"p":-1},"b":{"op":"clip","of":{"op":"time"},"lo":0,"hi":0.5}});
        assert_eq!(
            eval(&e, &[0.0, 1.0, 1.5, 2.0, 3.0]).unwrap().v,
            vec![0.0, 0.5, 0.25, 0.25, 0.5]
        );
        let mj = json!({"op":"minjerk","of":{"op":"time"},"keys":[[0,0],[1,1],[2,1]]});
        let v = eval(&mj, &[-1.0, 0.5, 1.0, 5.0]).unwrap().v;
        assert_eq!(v, vec![0.0, 0.5, 1.0, 1.0]);
        let m = eval(&json!({"op":"min","args":[0.2,{"op":"time"}]}), &[0.0, 1.0])
            .unwrap()
            .v;
        assert_eq!(m, vec![0.0, 0.2]);
    }

    #[test]
    fn expressions_combine() {
        let e = json!({"op":"mul","args":[0.5,{"op":"gate","lo":1,"hi":2}]});
        assert_eq!(eval(&e, &[0.0, 1.0, 2.5]).unwrap().v, vec![0.0, 0.5, 0.0]);
        let e = json!({"op":"volume","of":4.0});
        assert_eq!(eval(&e, &[0.0]).unwrap().v, vec![0.5, 4.0, 0.5]);
        let e = json!({"op":"shift","by":1,"of":{"op":"keys","keys":[[0,[0,0,0]],[1,[1,2,3]]]}});
        assert_eq!(eval(&e, &[2.0]).unwrap().v, vec![1.0, 2.0, 3.0]);
    }
}
