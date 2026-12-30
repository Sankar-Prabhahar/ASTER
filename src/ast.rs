use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub end_col: usize,
}
impl Span {
    pub fn new(line: usize, col: usize) -> Self {
        Self {
            line,
            col,
            end_col: col,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TypeExpr {
    Named(String, Vec<TypeExpr>),
}
impl TypeExpr {
    pub fn named(n: &str) -> Self {
        TypeExpr::Named(n.to_string(), vec![])
    }
    pub fn render(&self) -> String {
        match self {
            TypeExpr::Named(n, args) if args.is_empty() => n.clone(),
            TypeExpr::Named(n, args) => format!(
                "{}<{}>",
                n,
                args.iter()
                    .map(|a| a.render())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
    pub fn base(&self) -> &str {
        match self {
            TypeExpr::Named(n, _) => n,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    Text(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Var(String),
    Field(Box<Expr>, String),
    Call(String, Vec<Expr>),
    BinOp(Box<Expr>, String, Box<Expr>),
    List(Vec<Expr>),
    Env(String),
    EnvOptional(String),
}
impl Expr {
    pub fn span(&self) -> Span {
        Span::new(1, 1)
    }
    pub fn vars(&self, out: &mut Vec<String>) {
        match self {
            Expr::Var(v) => out.push(v.clone()),
            Expr::Field(e, _) => e.vars(out),
            Expr::Call(_, a) => a.iter().for_each(|e| e.vars(out)),
            Expr::BinOp(a, _, b) => {
                a.vars(out);
                b.vars(out);
            }
            Expr::List(a) => a.iter().for_each(|e| e.vars(out)),
            _ => {}
        }
    }
    pub fn render(&self) -> String {
        match self {
            Expr::Text(s) => format!("\"{}\"", escape_str(s)),
            Expr::Int(i) => i.to_string(),
            Expr::Float(f) => {
                if f.fract() == 0.0 {
                    format!("{:.1}", f)
                } else {
                    f.to_string()
                }
            }
            Expr::Bool(b) => b.to_string(),
            Expr::Var(v) => v.clone(),
            Expr::Field(e, f) => format!("{}.{}", e.render(), f),
            Expr::Call(n, a) => format!(
                "{}({})",
                n,
                a.iter().map(|x| x.render()).collect::<Vec<_>>().join(", ")
            ),
            Expr::BinOp(a, op, b) => format!("{} {} {}", a.render(), op, b.render()),
            Expr::List(a) => format!(
                "[{}]",
                a.iter().map(|x| x.render()).collect::<Vec<_>>().join(", ")
            ),
            Expr::Env(n) => format!("env(\"{}\")", n),
            Expr::EnvOptional(n) => format!("env_optional(\"{}\")", n),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderField {
    pub name: String,
    pub value: Expr,
    pub span: Span,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderDecl {
    pub name: String,
    pub fields: Vec<ProviderField>,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnumDecl {
    pub name: String,
    pub values: Vec<String>,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaField {
    pub name: String,
    pub ty: TypeExpr,
    pub bounds: Option<(f64, f64)>,
    pub span: Span,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaDecl {
    pub name: String,
    pub fields: Vec<SchemaField>,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Budget {
    pub max_model_calls: Option<i64>,
    pub max_input_tokens: Option<i64>,
    pub max_output_tokens: Option<i64>,
    /// Wall-clock workflow budget in seconds (fractional: `timeout: 500ms` = 0.5).
    pub timeout_secs: Option<f64>,
    pub max_concurrency: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StmtKind {
    Budget(Budget),
    Let(String, Expr),
    ComputeLet(String, Expr), // let x = compute <expr-or-call>
    InferLet {
        var: String,
        provider: String,
        input: Expr,
        instruction: String,
        output: String,
        temperature: f64,
        max_output_tokens: Option<i64>,
        fallback_provider: Option<String>,
        min_confidence: Option<f64>,
    },
    DecideLet {
        var: String,
        provider: String,
        input: Expr,
        choices: Vec<String>,
    },
    ActLet {
        var: String,
        tool: String,
        input: Expr,
        approval: String,
        idempotency_key: Option<Expr>,
    },
    Verify {
        target: String,
        asserts: Vec<Expr>,
    },
    Parallel(Vec<Stmt>),
    Return(Expr),
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowDecl {
    pub name: String,
    pub param: Option<(String, TypeExpr)>,
    pub ret: TypeExpr,
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Program {
    pub providers: Vec<ProviderDecl>,
    pub schemas: Vec<SchemaDecl>,
    pub enums: Vec<EnumDecl>,
    pub workflows: Vec<WorkflowDecl>,
}
impl Program {
    pub fn enum_decl(&self, n: &str) -> Option<&EnumDecl> {
        self.enums.iter().find(|e| e.name == n)
    }
    pub fn enum_map(&self) -> std::collections::BTreeMap<String, Vec<String>> {
        self.enums
            .iter()
            .map(|e| (e.name.clone(), e.values.clone()))
            .collect()
    }
    pub fn schema(&self, n: &str) -> Option<&SchemaDecl> {
        self.schemas.iter().find(|s| s.name == n)
    }
    pub fn provider(&self, n: &str) -> Option<&ProviderDecl> {
        self.providers.iter().find(|p| p.name == n)
    }
    pub fn workflow(&self, n: Option<&str>) -> Option<&WorkflowDecl> {
        match n {
            Some(n) => self.workflows.iter().find(|w| w.name == n),
            None => self.workflows.first(),
        }
    }
    /// Deterministic pretty-printer used by `aster fmt`.
    pub fn format(&self) -> String {
        let mut s = String::new();
        for p in &self.providers {
            s.push_str(&format!("provider {} = openai_compatible {{\n", p.name));
            for f in &p.fields {
                s.push_str(&format!("    {}: {}\n", f.name, f.value.render()));
            }
            s.push_str("}\n\n");
        }
        for e in &self.enums {
            s.push_str(&format!("enum {} {{ {} }}\n\n", e.name, e.values.join(" ")));
        }
        for sc in &self.schemas {
            s.push_str(&format!("schema {} {{\n", sc.name));
            for f in &sc.fields {
                match f.bounds {
                    Some((lo, hi)) => s.push_str(&format!(
                        "    {}: {}[{}, {}]\n",
                        f.name,
                        f.ty.render(),
                        fmt_num(lo),
                        fmt_num(hi)
                    )),
                    None => s.push_str(&format!("    {}: {}\n", f.name, f.ty.render())),
                }
            }
            s.push_str("}\n\n");
        }
        for w in &self.workflows {
            let param = match &w.param {
                Some((n, t)) => format!("{}: {}", n, t.render()),
                None => String::new(),
            };
            s.push_str(&format!(
                "workflow {}({}) -> {} {{\n",
                w.name,
                param,
                w.ret.render()
            ));
            s.push_str(&fmt_stmts(&w.stmts, 1));
            s.push_str("}\n\n");
        }
        s.trim_end().to_string() + "\n"
    }
}
fn fmt_stmts(stmts: &[Stmt], d: usize) -> String {
    let ind = "    ".repeat(d);
    let mut s = String::new();
    for st in stmts {
        match &st.kind {
            StmtKind::Budget(b) => {
                s.push_str(&format!("{}budget {{\n", ind));
                if let Some(v) = b.max_input_tokens {
                    s.push_str(&format!("{}    max_input_tokens: {}\n", ind, v));
                }
                if let Some(v) = b.max_output_tokens {
                    s.push_str(&format!("{}    max_output_tokens: {}\n", ind, v));
                }
                if let Some(v) = b.max_model_calls {
                    s.push_str(&format!("{}    max_model_calls: {}\n", ind, v));
                }
                if let Some(v) = b.timeout_secs {
                    if v.fract() == 0.0 {
                        s.push_str(&format!("{}    timeout: {}s\n", ind, v as u64));
                    } else {
                        s.push_str(&format!(
                            "{}    timeout: {}ms\n",
                            ind,
                            (v * 1000.0).round() as u64
                        ));
                    }
                }
                if let Some(v) = b.max_concurrency {
                    s.push_str(&format!("{}    max_concurrency: {}\n", ind, v));
                }
                s.push_str(&format!("{}}}\n\n", ind));
            }
            StmtKind::Let(n, e) => s.push_str(&format!("{}let {} = {}\n\n", ind, n, e.render())),
            StmtKind::ComputeLet(n, e) => {
                s.push_str(&format!("{}let {} = compute {}\n\n", ind, n, e.render()))
            }
            StmtKind::InferLet {
                var,
                provider,
                input,
                instruction,
                output,
                temperature,
                max_output_tokens,
                fallback_provider,
                min_confidence,
            } => {
                s.push_str(&format!("{}let {} = infer {} {{\n", ind, var, provider));
                s.push_str(&format!("{}    input: {}\n", ind, input.render()));
                s.push_str(&format!(
                    "{}    instruction: \"{}\"\n",
                    ind,
                    escape_str(instruction)
                ));
                s.push_str(&format!("{}    output: {}\n", ind, output));
                s.push_str(&format!(
                    "{}    temperature: {}\n",
                    ind,
                    Expr::Float(*temperature).render()
                ));
                if let Some(m) = max_output_tokens {
                    s.push_str(&format!("{}    max_output_tokens: {}\n", ind, m));
                }
                if let Some(f) = fallback_provider {
                    s.push_str(&format!("{}    fallback: {}\n", ind, f));
                }
                if let Some(mc) = min_confidence {
                    s.push_str(&format!(
                        "{}    min_confidence: {}\n",
                        ind,
                        Expr::Float(*mc).render()
                    ));
                }
                s.push_str(&format!("{}}}\n\n", ind));
            }
            StmtKind::DecideLet {
                var,
                provider,
                input,
                choices,
            } => {
                s.push_str(&format!("{}let {} = decide {} {{\n", ind, var, provider));
                s.push_str(&format!("{}    input: {}\n", ind, input.render()));
                s.push_str(&format!(
                    "{}    choices: [{}]\n",
                    ind,
                    choices
                        .iter()
                        .map(|c| format!("\"{}\"", escape_str(c)))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
                s.push_str(&format!("{}}}\n\n", ind));
            }
            StmtKind::ActLet {
                var,
                tool,
                input,
                approval,
                idempotency_key,
            } => {
                s.push_str(&format!("{}let {} = act {} {{\n", ind, var, tool));
                s.push_str(&format!("{}    input: {}\n", ind, input.render()));
                s.push_str(&format!("{}    approval: {}\n", ind, approval));
                if let Some(k) = idempotency_key {
                    s.push_str(&format!("{}    idempotency_key: {}\n", ind, k.render()));
                }
                s.push_str(&format!("{}}}\n\n", ind));
            }
            StmtKind::Verify { target, asserts } => {
                s.push_str(&format!("{}verify {} {{\n", ind, target));
                for a in asserts {
                    s.push_str(&format!("{}    assert {}\n", ind, a.render()));
                }
                s.push_str(&format!("{}}}\n\n", ind));
            }
            StmtKind::Parallel(inner) => {
                s.push_str(&format!("{}parallel {{\n", ind));
                s.push_str(&fmt_stmts(inner, d + 1));
                s.push_str(&format!("{}}}\n\n", ind));
            }
            StmtKind::Return(e) => s.push_str(&format!("{}return {}\n", ind, e.render())),
        }
    }
    s
}
pub type SchemaMap = BTreeMap<String, SchemaDecl>;

/// Escape a string for emission inside a double-quoted ASTER string literal.
/// Backslashes MUST be escaped first: the lexer treats `\x` as escape-x, so an
/// unescaped backslash silently changes the value on `aster fmt` round-trip
/// (e.g. `"a\b"` would re-parse as `"ab"`).
fn escape_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

pub fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        v.to_string()
    }
}
