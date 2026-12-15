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
            Ok(eval_binop(&l, op, &r))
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
        "abs" => Value::Int(a0.as_i64().unwrap_or(0).abs()),
        "min" => Value::Int(args.iter().filter_map(|x| x.as_i64()).min().unwrap_or(0)),
        "max" => Value::Int(args.iter().filter_map(|x| x.as_i64()).max().unwrap_or(0)),
        "contains" => {
            let hay = a0.as_text();
            let needle = args.get(1).map(|x| x.as_text()).unwrap_or_default();
            Value::Bool(hay.contains(&needle))
        }
        "parse_int" => Value::Int(a0.as_text().trim().parse::<i64>().unwrap_or(0)),
        "parse_float" => Value::Float(a0.as_text().trim().parse::<f64>().unwrap_or(0.0)),
        "to_text" => Value::Text(a0.as_text()),
        "clamp_int" => {
            let v = a0.as_i64().unwrap_or(0);
            let lo = args.get(1).and_then(|x| x.as_i64()).unwrap_or(i64::MIN);
            let hi = args.get(2).and_then(|x| x.as_i64()).unwrap_or(i64::MAX);
            Value::Int(v.clamp(lo, hi))
        }
        "count_words" => Value::Int(a0.as_text().split_whitespace().count() as i64),
        _ => return Err(format!("unknown compute builtin '{}'", name)),
    })
}

pub fn eval_binop(l: &Value, op: &str, r: &Value) -> Value {
    match op {
        "+" => {
            if let (Some(a), Some(b)) = (l.as_i64(), r.as_i64()) {
                if matches!(l, Value::Float(_)) || matches!(r, Value::Float(_)) {
                    return Value::Float(
                        l.as_f64().unwrap_or(a as f64) + r.as_f64().unwrap_or(b as f64),
                    );
                }
                return Value::Int(a + b);
            }
            Value::Text(format!("{}{}", l.as_text(), r.as_text()))
        }
        "-" => Value::Int(l.as_i64().unwrap_or(0) - r.as_i64().unwrap_or(0)),
        "*" => Value::Int(l.as_i64().unwrap_or(0) * r.as_i64().unwrap_or(0)),
        "/" => {
            let d = r.as_i64().unwrap_or(1);
            Value::Int(if d == 0 {
                0
            } else {
                l.as_i64().unwrap_or(0) / d
            })
        }
        ">=" => cmp_num(l, r)
            .map(|c| Value::Bool(c >= 0))
            .unwrap_or(Value::Bool(false)),
        "<=" => cmp_num(l, r)
            .map(|c| Value::Bool(c <= 0))
            .unwrap_or(Value::Bool(false)),
        ">" => cmp_num(l, r)
            .map(|c| Value::Bool(c > 0))
            .unwrap_or(Value::Bool(false)),
        "<" => cmp_num(l, r)
            .map(|c| Value::Bool(c < 0))
            .unwrap_or(Value::Bool(false)),
        "==" => Value::Bool(values_equal(l, r)),
        "!=" => Value::Bool(!values_equal(l, r)),
        _ => l.clone(),
    }
}
fn cmp_num(l: &Value, r: &Value) -> Option<i32> {
    let a = l.as_f64()?;
    let b = r.as_f64()?;
    Some(if a < b {
        -1
    } else if a > b {
        1
    } else {
        0
    })
}
pub fn values_equal(a: &Value, b: &Value) -> bool {
    if let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) {
        if matches!(a, Value::Int(_) | Value::Float(_))
            && matches!(b, Value::Int(_) | Value::Float(_))
        {
            return x == y;
        }
    }
    a.to_json() == b.to_json()
}
