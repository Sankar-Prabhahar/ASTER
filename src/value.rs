use crate::ast::*;
use serde_json::{json, Value as Json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Text(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
    Json(Json),
    Null,
}
impl Value {
    pub fn to_json(&self) -> Json {
        match self {
            Value::Text(s) => json!(s),
            Value::Int(i) => json!(i),
            Value::Float(f) => json!(f),
            Value::Bool(b) => json!(b),
            Value::List(v) => Json::Array(v.iter().map(|x| x.to_json()).collect()),
            Value::Map(m) => {
                Json::Object(m.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
            }
            Value::Json(j) => j.clone(),
            Value::Null => Json::Null,
        }
    }
    pub fn from_json(j: &Json) -> Value {
        match j {
            Json::String(s) => Value::Text(s.clone()),
            Json::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Int(i)
                } else {
                    Value::Float(n.as_f64().unwrap_or(0.0))
                }
            }
            Json::Bool(b) => Value::Bool(*b),
            Json::Array(a) => Value::List(a.iter().map(Value::from_json).collect()),
            Json::Object(o) => Value::Map(
                o.iter()
                    .map(|(k, v)| (k.clone(), Value::from_json(v)))
                    .collect(),
            ),
            Json::Null => Value::Null,
        }
    }
    pub fn as_text(&self) -> String {
        match self {
            Value::Text(s) => s.clone(),
            Value::Json(Json::String(s)) => s.clone(),
            x => x.to_json().to_string(),
        }
    }
    pub fn field(&self, name: &str) -> Option<Value> {
        match self {
            Value::Map(m) => m.get(name).cloned(),
            Value::Json(Json::Object(o)) => o.get(name).map(Value::from_json),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Float(f) => Some(*f as i64),
            Value::Json(j) => j.as_i64().or_else(|| j.as_f64().map(|f| f as i64)),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            Value::Json(j) => j.as_f64(),
            _ => None,
        }
    }
    pub fn truthy(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Text(s) => !s.is_empty(),
            Value::Null => false,
            _ => true,
        }
    }
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Text(_) => "Text",
            Value::Int(_) => "Int",
            Value::Float(_) => "Float",
            Value::Bool(_) => "Bool",
            Value::List(_) => "List<Json>",
            Value::Map(_) => "Json",
            Value::Json(_) => "Json",
            Value::Null => "Json",
        }
    }
}

pub fn eval_expr(e: &Expr, env: &BTreeMap<String, Value>) -> Result<Value, String> {
    match e {
        Expr::Text(s) => Ok(Value::Text(s.clone())),
        Expr::Int(i) => Ok(Value::Int(*i)),
        Expr::Float(f) => Ok(Value::Float(*f)),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Var(v) => env
            .get(v)
            .cloned()
            .ok_or_else(|| format!("undefined variable '{}'", v)),
        Expr::Env(n) => std::env::var(n)
            .map(Value::Text)
            .map_err(|_| format!("environment variable '{}' is not set", n)),
        Expr::EnvOptional(n) => Ok(std::env::var(n).map(Value::Text).unwrap_or(Value::Null)),
        Expr::Field(inner, f) => {
            let v = eval_expr(inner, env)?;
            v.field(f)
                .ok_or_else(|| format!("field '{}' not found on {}", f, v.to_json()))
        }
        Expr::List(items) => {
            let mut out = Vec::new();
            for x in items {
                out.push(eval_expr(x, env)?);
            }
            Ok(Value::List(out))
        }
        Expr::Call(name, args) => {
            let mut av = Vec::new();
            for a in args {
                av.push(eval_expr(a, env)?);
            }
            eval_call(name, &av)
        }
        Expr::BinOp(a, op, b) => {
            if op == "&&" {
                let l = eval_expr(a, env)?;
                if !l.truthy() {
                    return Ok(Value::Bool(false));
                }
                return Ok(Value::Bool(eval_expr(b, env)?.truthy()));
            }
            if op == "||" {
                let l = eval_expr(a, env)?;
                if l.truthy() {
                    return Ok(Value::Bool(true));
                }
                return Ok(Value::Bool(eval_expr(b, env)?.truthy()));
            }
            let l = eval_expr(a, env)?;
            let r = eval_expr(b, env)?;
            eval_binop(&l, op, &r)
        }
    }
}

fn eval_call(name: &str, args: &[Value]) -> Result<Value, String> {
    let a0 = args.first().cloned().unwrap_or(Value::Text(String::new()));
    Ok(match name {
        "trim" => Value::Text(a0.as_text().trim().to_string()),
        "lower" => Value::Text(a0.as_text().to_lowercase()),
        "upper" => Value::Text(a0.as_text().to_uppercase()),
        "length" => Value::Int(match &a0 {
            Value::Text(s) => s.chars().count() as i64,
            Value::List(v) => v.len() as i64,
            _ => a0.as_text().chars().count() as i64,
        }),
        "concat" => {
            let mut s = String::new();
            for a in args {
                s.push_str(&a.as_text());
            }
            Value::Text(s)
        }
        "abs" => {
            if is_float_value(&a0) {
                let f = a0.as_f64().unwrap_or(0.0).abs();
                float_result(f, "abs")?
            } else {
                let v = a0.as_i64().ok_or_else(|| {
                    format!("abs requires a numeric argument, got {}", a0.type_name())
                })?;
                Value::Int(v.checked_abs().ok_or_else(|| {
                    "abs overflow: i64::MIN has no positive representation".to_string()
                })?)
            }
        }
        "min" | "max" => {
            if args.is_empty() {
                return Err(format!("{} requires at least one argument", name));
            }
            if args.iter().any(is_float_value) {
                // Mixed Int/Float: compare in f64 and preserve Float (never truncate).
                let mut vals = Vec::with_capacity(args.len());
                for x in args {
                    match x.as_f64() {
                        Some(f) if f.is_finite() => vals.push(f),
                        _ => {
                            return Err(format!(
                                "{} requires numeric arguments, got {}",
                                name,
                                x.type_name()
                            ))
                        }
                    }
                }
                let best = if name == "min" {
                    vals.iter().copied().reduce(f64::min).unwrap_or(0.0)
                } else {
                    vals.iter().copied().reduce(f64::max).unwrap_or(0.0)
                };
                float_result(best, name)?
            } else {
                let mut vals = Vec::with_capacity(args.len());
                for x in args {
                    match int_operand(x, name) {
                        Ok(v) => vals.push(v),
                        Err(e) => return Err(e),
                    }
                }
                Value::Int(if name == "min" {
                    *vals.iter().min().unwrap_or(&0)
                } else {
                    *vals.iter().max().unwrap_or(&0)
                })
            }
        }
        "contains" => {
            let hay = a0.as_text();
            let needle = args.get(1).map(|x| x.as_text()).unwrap_or_default();
            Value::Bool(hay.contains(&needle))
        }
        // Invalid input is a loud error, never a silent 0 that downstream
        // arithmetic/scoring would treat as a real value.
        "parse_int" => match a0.as_text().trim().parse::<i64>() {
            Ok(v) => Value::Int(v),
            Err(e) => return Err(format!("parse_int({:?}): {}", a0.as_text().trim(), e)),
        },
        "parse_float" => match a0.as_text().trim().parse::<f64>() {
            Ok(v) if v.is_finite() => Value::Float(v),
            Ok(_) => {
                return Err(format!(
                    "parse_float({:?}): non-finite value",
                    a0.as_text().trim()
                ))
            }
            Err(e) => return Err(format!("parse_float({:?}): {}", a0.as_text().trim(), e)),
        },
        "to_text" => Value::Text(a0.as_text()),
        "clamp_int" => {
            // Loud failure on non-numeric input, matching parse_int: a silent 0
            // (the old unwrap_or(0)) would flow into downstream arithmetic and
            // scoring as a real value, masking type errors in verify asserts.
            let v = a0.as_i64().ok_or_else(|| {
                format!(
                    "clamp_int requires a numeric first argument, got {}",
                    a0.type_name()
                )
            })?;
            // Absent bounds mean "unbounded" (documented); present-but-non-numeric
            // bounds are errors, never silent full-range coercions.
            let lo = match args.get(1) {
                Some(x) => x.as_i64().ok_or_else(|| {
                    format!(
                        "clamp_int: lower bound must be numeric, got {}",
                        x.type_name()
                    )
                })?,
                None => i64::MIN,
            };
            let hi = match args.get(2) {
                Some(x) => x.as_i64().ok_or_else(|| {
                    format!(
                        "clamp_int: upper bound must be numeric, got {}",
                        x.type_name()
                    )
                })?,
                None => i64::MAX,
            };
            if lo > hi {
                return Err(format!(
                    "clamp_int: lower bound {} exceeds upper bound {}",
                    lo, hi
                ));
            }
            Value::Int(v.clamp(lo, hi))
        }
        "count_words" => Value::Int(a0.as_text().split_whitespace().count() as i64),
        _ => return Err(format!("unknown compute builtin '{}'", name)),
    })
}

fn is_float_value(v: &Value) -> bool {
    match v {
        Value::Float(_) => true,
        Value::Json(j) => j.is_f64(),
        _ => false,
    }
}

fn int_operand(v: &Value, op: &str) -> Result<i64, String> {
    if is_float_value(v) {
        return Err(format!(
            "operator '{}' received a Float in integer mode",
            op
        ));
    }
    v.as_i64().ok_or_else(|| {
        format!(
            "operator '{}' requires numeric operands, got {}",
            op,
            v.type_name()
        )
    })
}

fn float_result(v: f64, op: &str) -> Result<Value, String> {
    if v.is_finite() {
        Ok(Value::Float(v))
    } else {
        Err(format!("non-finite float result from '{}'", op))
    }
}

pub fn eval_binop(l: &Value, op: &str, r: &Value) -> Result<Value, String> {
    match op {
        "+" => {
            // Float + numeric stays Float; Float + non-numeric falls through to
            // text concatenation (consistent with Text + Int and the checker).
            if is_float_value(l) || is_float_value(r) {
                if let (Some(a), Some(b)) = (l.as_f64(), r.as_f64()) {
                    return float_result(a + b, "+");
                }
            }
            if matches!(l, Value::Int(_) | Value::Json(_))
                && matches!(r, Value::Int(_) | Value::Json(_))
            {
                if let (Some(a), Some(b)) = (int_operand(l, "+").ok(), int_operand(r, "+").ok()) {
                    return a
                        .checked_add(b)
                        .map(Value::Int)
                        .ok_or_else(|| format!("integer overflow: {} + {}", a, b));
                }
            }
            // Non-numeric '+' remains text concatenation (e.g. Text + Int).
            Ok(Value::Text(format!("{}{}", l.as_text(), r.as_text())))
        }
        "-" | "*" | "/" => {
            if is_float_value(l) || is_float_value(r) {
                let a = l.as_f64().ok_or_else(|| {
                    format!(
                        "operator '{}' requires numeric operands, got {}",
                        op,
                        l.type_name()
                    )
                })?;
                let b = r.as_f64().ok_or_else(|| {
                    format!(
                        "operator '{}' requires numeric operands, got {}",
                        op,
                        r.type_name()
                    )
                })?;
                if op == "/" && b == 0.0 {
                    return Err("division by zero".to_string());
                }
                let v = match op {
                    "-" => a - b,
                    "*" => a * b,
                    _ => a / b,
                };
                return float_result(v, op);
            }
            let a = int_operand(l, op)?;
            let b = int_operand(r, op)?;
            let v = match op {
                "-" => a
                    .checked_sub(b)
                    .ok_or_else(|| format!("integer overflow: {} - {}", a, b))?,
                "*" => a
                    .checked_mul(b)
                    .ok_or_else(|| format!("integer overflow: {} * {}", a, b))?,
                _ => {
                    if b == 0 {
                        return Err("division by zero".to_string());
                    }
                    a.checked_div(b)
                        .ok_or_else(|| format!("integer overflow: {} / {}", a, b))?
                }
            };
            Ok(Value::Int(v))
        }
        ">=" | "<=" | ">" | "<" => {
            // Ordering comparisons require numeric operands. Returning false
            // for Text silently turns type errors into failed verifications
            // with no diagnostic; fail loudly instead. (== / != stay total.)
            let c = cmp_num(l, r).ok_or_else(|| {
                format!(
                    "operator '{}' requires numeric operands, got {} and {}",
                    op,
                    l.type_name(),
                    r.type_name()
                )
            })?;
            Ok(Value::Bool(match op {
                ">=" => c >= 0,
                "<=" => c <= 0,
                ">" => c > 0,
                _ => c < 0,
            }))
        }
        "==" => Ok(Value::Bool(values_equal(l, r))),
        "!=" => Ok(Value::Bool(!values_equal(l, r))),
        _ => Err(format!("unsupported operator '{}'", op)),
    }
}
fn cmp_num(l: &Value, r: &Value) -> Option<i32> {
    // Exact i64 comparison when both operands are integers (f64 would lose
    // precision beyond 2^53); f64 comparison otherwise.
    let is_int = |v: &Value| match v {
        Value::Int(_) => true,
        Value::Json(j) => j.as_i64().is_some(),
        _ => false,
    };
    if is_int(l) && is_int(r) {
        let a = l.as_i64()?;
        let b = r.as_i64()?;
        return Some(a.cmp(&b) as i32);
    }
    let a = l.as_f64()?;
    let b = r.as_f64()?;
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    Some(if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    })
}
pub fn values_equal(a: &Value, b: &Value) -> bool {
    // Exact integer equality first: f64 comparison loses precision beyond 2^53
    // (2^53+1 == 2^53 would wrongly hold), and ordering comparisons (cmp_num)
    // are already exact for integers — == must not be laxer than <.
    let as_exact_int = |v: &Value| -> Option<i64> {
        match v {
            Value::Int(i) => Some(*i),
            Value::Json(j) => j.as_i64(),
            _ => None,
        }
    };
    if let (Some(x), Some(y)) = (as_exact_int(a), as_exact_int(b)) {
        return x == y;
    }
    if let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) {
        if matches!(a, Value::Int(_) | Value::Float(_))
            && matches!(b, Value::Int(_) | Value::Float(_))
        {
            return x == y;
        }
    }
    a.to_json() == b.to_json()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bin(a: Value, op: &str, b: Value) -> Result<Value, String> {
        eval_binop(&a, op, &b)
    }

    #[test]
    fn arithmetic_is_checked_and_float_aware() {
        assert_eq!(
            bin(Value::Int(7), "/", Value::Int(2)).unwrap(),
            Value::Int(3)
        );
        assert_eq!(
            bin(Value::Float(7.0), "/", Value::Float(2.0)).unwrap(),
            Value::Float(3.5)
        );
        assert_eq!(
            bin(Value::Float(7.0), "-", Value::Int(2)).unwrap(),
            Value::Float(5.0)
        );
        assert_eq!(
            bin(Value::Float(1.5), "*", Value::Int(2)).unwrap(),
            Value::Float(3.0)
        );
        assert!(bin(Value::Int(1), "/", Value::Int(0))
            .unwrap_err()
            .contains("division by zero"));
        assert!(bin(Value::Float(1.0), "/", Value::Float(0.0))
            .unwrap_err()
            .contains("division by zero"));
        assert!(bin(Value::Int(i64::MAX), "+", Value::Int(1))
            .unwrap_err()
            .contains("overflow"));
        assert!(bin(Value::Int(i64::MIN), "/", Value::Int(-1))
            .unwrap_err()
            .contains("overflow"));
        assert!(bin(Value::Text("x".into()), "-", Value::Int(1)).is_err());
        assert_eq!(
            bin(Value::Text("a".into()), "+", Value::Text("b".into())).unwrap(),
            Value::Text("ab".into())
        );
        assert_eq!(
            bin(Value::Text("a".into()), "+", Value::Int(1)).unwrap(),
            Value::Text("a1".into())
        );
        // Text + Float (and Float + Text) stays concatenation, matching the checker.
        assert_eq!(
            bin(Value::Text("v=".into()), "+", Value::Float(1.5)).unwrap(),
            Value::Text("v=1.5".into())
        );
        assert_eq!(
            bin(Value::Float(1.5), "+", Value::Text("x".into())).unwrap(),
            Value::Text("1.5x".into())
        );
        // Non-finite float results are rejected rather than emitted as JSON null.
        assert!(bin(Value::Float(f64::MAX), "*", Value::Float(2.0))
            .unwrap_err()
            .contains("non-finite"));

        let env = BTreeMap::new();
        let abs_min = Expr::Call("abs".to_string(), vec![Expr::Int(i64::MIN)]);
        assert!(eval_expr(&abs_min, &env).is_err());
        // abs/min/max preserve Float instead of truncating through i64.
        let abs_f = Expr::Call("abs".to_string(), vec![Expr::Float(-2.9)]);
        assert_eq!(eval_expr(&abs_f, &env).unwrap(), Value::Float(2.9));
        let min_f = Expr::Call("min".to_string(), vec![Expr::Float(2.9), Expr::Int(3)]);
        assert_eq!(eval_expr(&min_f, &env).unwrap(), Value::Float(2.9));
        let max_i = Expr::Call("max".to_string(), vec![Expr::Int(2), Expr::Int(5)]);
        assert_eq!(eval_expr(&max_i, &env).unwrap(), Value::Int(5));
        let min_bad = Expr::Call(
            "min".to_string(),
            vec![Expr::Text("x".to_string()), Expr::Int(1)],
        );
        assert!(eval_expr(&min_bad, &env).is_err());
        let min_empty = Expr::Call("min".to_string(), vec![]);
        assert!(eval_expr(&min_empty, &env).is_err());
        // parse_int/parse_float fail loudly instead of silently returning 0.
        let pi_bad = Expr::Call("parse_int".to_string(), vec![Expr::Text("abc".to_string())]);
        assert!(eval_expr(&pi_bad, &env).unwrap_err().contains("parse_int"));
        let pi_ok = Expr::Call(
            "parse_int".to_string(),
            vec![Expr::Text(" 42 ".to_string())],
        );
        assert_eq!(eval_expr(&pi_ok, &env).unwrap(), Value::Int(42));
        let pf_bad = Expr::Call(
            "parse_float".to_string(),
            vec![Expr::Text("x1.5".to_string())],
        );
        assert!(eval_expr(&pf_bad, &env).is_err());
        let pf_inf = Expr::Call(
            "parse_float".to_string(),
            vec![Expr::Text("inf".to_string())],
        );
        assert!(eval_expr(&pf_inf, &env).is_err());
        // Ordering comparisons on non-numerics are errors, not silent false.
        assert!(bin(Value::Text("a".into()), "<", Value::Text("b".into())).is_err());
        assert!(bin(Value::Text("a".into()), ">=", Value::Int(1)).is_err());
        // Exact i64 comparison beyond f64 precision (2^53 + 1 > 2^53).
        assert_eq!(
            bin(
                Value::Int(9_007_199_254_740_993),
                ">",
                Value::Int(9_007_199_254_740_992)
            )
            .unwrap(),
            Value::Bool(true)
        );
        // && / || short-circuit: RHS (division by zero) is never evaluated.
        let sc_and = Expr::BinOp(
            Box::new(Expr::Bool(false)),
            "&&".to_string(),
            Box::new(Expr::BinOp(
                Box::new(Expr::Int(1)),
                "/".to_string(),
                Box::new(Expr::Int(0)),
            )),
        );
        assert_eq!(eval_expr(&sc_and, &env).unwrap(), Value::Bool(false));
        let sc_or = Expr::BinOp(
            Box::new(Expr::Bool(true)),
            "||".to_string(),
            Box::new(Expr::BinOp(
                Box::new(Expr::Int(1)),
                "/".to_string(),
                Box::new(Expr::Int(0)),
            )),
        );
        assert_eq!(eval_expr(&sc_or, &env).unwrap(), Value::Bool(true));
        let clamp_bad = Expr::Call(
            "clamp_int".to_string(),
            vec![Expr::Int(5), Expr::Int(10), Expr::Int(1)],
        );
        assert!(eval_expr(&clamp_bad, &env).is_err());
    }

    #[test]
    fn equality_is_exact_beyond_f64_precision() {
        // Regression: == used to compare Ints via f64, so 2^53+1 == 2^53
        // wrongly held while ordering comparisons (<) were exact.
        let big = 9_007_199_254_740_993i64; // 2^53 + 1
        let near = 9_007_199_254_740_992i64; // 2^53
        assert_eq!(
            bin(Value::Int(big), "==", Value::Int(near)).unwrap(),
            Value::Bool(false),
            "2^53+1 must not equal 2^53 under =="
        );
        assert_eq!(
            bin(Value::Int(big), "==", Value::Int(big)).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            bin(Value::Int(big), "!=", Value::Int(near)).unwrap(),
            Value::Bool(true)
        );
        // Mixed Int/Float still compares numerically (1 == 1.0).
        assert_eq!(
            bin(Value::Int(1), "==", Value::Float(1.0)).unwrap(),
            Value::Bool(true)
        );
        // JSON integers use the same exact path.
        let jbig = Value::Json(serde_json::json!(big));
        let jnear = Value::Json(serde_json::json!(near));
        assert_eq!(values_equal(&jbig, &jnear), false);
    }

    #[test]
    fn clamp_int_fails_loudly_on_non_numeric_input() {
        // Regression: clamp_int used to coerce a non-numeric first argument
        // to 0 silently (unwrap_or(0)), masking type errors downstream.
        let env = BTreeMap::new();
        let bad = Expr::Call(
            "clamp_int".to_string(),
            vec![Expr::Text("abc".into()), Expr::Int(1), Expr::Int(5)],
        );
        assert!(eval_expr(&bad, &env).is_err(), "non-numeric value must fail loudly");
        let bad_bound = Expr::Call(
            "clamp_int".to_string(),
            vec![Expr::Int(3), Expr::Text("lo".into()), Expr::Int(5)],
        );
        assert!(eval_expr(&bad_bound, &env).is_err(), "non-numeric bound must fail loudly");
        // Numeric paths unchanged, including absent bounds (unbounded).
        assert_eq!(
            eval_expr(
                &Expr::Call(
                    "clamp_int".to_string(),
                    vec![Expr::Int(9), Expr::Int(1), Expr::Int(5)]
                ),
                &env
            )
            .unwrap(),
            Value::Int(5)
        );
        assert_eq!(
            eval_expr(
                &Expr::Call("clamp_int".to_string(), vec![Expr::Int(9)]),
                &env
            )
            .unwrap(),
            Value::Int(9)
        );
        // Float truncates to Int as before (as_i64 semantics).
        assert_eq!(
            eval_expr(
                &Expr::Call(
                    "clamp_int".to_string(),
                    vec![Expr::Float(2.9), Expr::Int(0), Expr::Int(5)]
                ),
                &env
            )
            .unwrap(),
            Value::Int(2)
        );
    }
}
