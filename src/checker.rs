use crate::ast::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Effect {
    Pure,
    /// Reads external state (freshness-bound; cache only with TTL rules).
    Read,
    /// Model inference (nondeterministic; never blindly reused or removed).
    Inference,
    Io,
    ToolCall,
    StateMutation,
    Random,
    Network,
    /// External write that cannot simply be undone (explicit approval policy).
    Irreversible,
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub code: String,
    pub message: String,
    pub line: usize,
    pub col: usize,
    pub is_error: bool,
}
impl Diagnostic {
    pub fn render(&self) -> String {
        format!(
            "{}:{}:{}: {} {}: {}",
            if self.is_error { "error" } else { "warning" },
            self.line,
            self.col,
            self.code,
            if self.is_error { "error" } else { "warning" },
            self.message
        )
    }
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"code": self.code, "message": self.message, "line": self.line, "col": self.col, "severity": if self.is_error {"error"} else {"warning"}})
    }
}

pub const PRIMITIVES: &[&str] = &[
    "Text", "Int", "Float", "Bool", "Bytes", "Json", "Duration", "Path",
];
pub const GENERICS: &[&str] = &[
    "List",
    "Map",
    "Option",
    "Result",
    "Candidate",
    "Verified",
    "Schema",
    "Tensor",
    "Embedding",
    "Stream",
    "Tokens",
];
pub const COMPUTE_BUILTINS: &[&str] = &[
    "trim",
    "lower",
    "upper",
    "length",
    "concat",
    "abs",
    "min",
    "max",
    "contains",
    "parse_int",
    "parse_float",
    "to_text",
    "clamp_int",
    "count_words",
];

fn defined_type(p: &Program, t: &TypeExpr) -> bool {
    let b = t.base();
    if PRIMITIVES.contains(&b) || GENERICS.contains(&b) {
        return true;
    }
    if p.schema(b).is_some() || p.enum_decl(b).is_some() {
        return true;
    }
    let TypeExpr::Named(_, args) = t;
    args.iter().all(|a| defined_type(p, a))
}

fn collect_vars(e: &Expr, out: &mut Vec<String>) {
    e.vars(out);
}

pub fn check_program(p: &Program) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    // duplicate schemas/providers/workflows
    let mut seen = BTreeSet::new();
    for s in &p.schemas {
        if !seen.insert(s.name.clone()) {
            diags.push(Diagnostic {
                code: "TYPE001".into(),
                message: format!("duplicate schema '{}'", s.name),
                line: s.span.line,
                col: s.span.col,
                is_error: true,
            });
        }
    }
    for s in &p.schemas {
        for f in &s.fields {
            if !defined_type(p, &f.ty) {
                diags.push(Diagnostic {
                    code: "TYPE002".into(),
                    message: format!("unknown type '{}' for field '{}'", f.ty.render(), f.name),
                    line: f.span.line,
                    col: f.span.col,
                    is_error: true,
                });
            }
            if let Some((lo, hi)) = f.bounds {
                if lo > hi {
                    diags.push(Diagnostic {
                        code: "TYPE004".into(),
                        message: format!(
                            "invalid bounds [{}, {}] for field '{}': lower bound exceeds upper",
                            lo, hi, f.name
                        ),
                        line: f.span.line,
                        col: f.span.col,
                        is_error: true,
                    });
                }
                if !matches!(f.ty.base(), "Int" | "Float") {
                    diags.push(Diagnostic {
                        code: "TYPE005".into(),
                        message: format!(
                            "bounds only apply to Int/Float fields ('{}' is {})",
                            f.name,
                            f.ty.render()
                        ),
                        line: f.span.line,
                        col: f.span.col,
                        is_error: true,
                    });
                }
            }
        }
    }
    let mut seen_enum = BTreeSet::new();
    for e in &p.enums {
        if !seen_enum.insert(e.name.clone()) {
            diags.push(Diagnostic {
                code: "TYPE006".into(),
                message: format!("duplicate enum '{}'", e.name),
                line: e.span.line,
                col: e.span.col,
                is_error: true,
            });
        }
        if e.values.is_empty() {
            diags.push(Diagnostic {
                code: "TYPE007".into(),
                message: format!("enum '{}' has no values", e.name),
                line: e.span.line,
                col: e.span.col,
                is_error: true,
            });
        }
        let mut vs = BTreeSet::new();
        for v in &e.values {
            if !vs.insert(v.clone()) {
                diags.push(Diagnostic {
                    code: "TYPE008".into(),
                    message: format!("duplicate value '{}' in enum '{}'", v, e.name),
                    line: e.span.line,
                    col: e.span.col,
                    is_error: true,
                });
            }
        }
    }
    let mut seenw = BTreeSet::new();
    for w in &p.workflows {
        if !seenw.insert(w.name.clone()) {
            diags.push(Diagnostic {
                code: "TYPE003".into(),
                message: format!("duplicate workflow '{}'", w.name),
                line: w.span.line,
                col: w.span.col,
                is_error: true,
            });
        }
        check_workflow(p, w, &mut diags);
    }
    diags
}

fn check_workflow(p: &Program, w: &WorkflowDecl, diags: &mut Vec<Diagnostic>) {
    if !defined_type(p, &w.ret) {
        diags.push(Diagnostic {
            code: "TYPE010".into(),
            message: format!("unknown return type '{}'", w.ret.render()),
            line: w.span.line,
            col: w.span.col,
            is_error: true,
        });
    }
    let mut env: BTreeMap<String, TypeExpr> = BTreeMap::new();
    if let Some((n, t)) = &w.param {
        if !defined_type(p, t) {
            diags.push(Diagnostic {
                code: "TYPE011".into(),
                message: format!("unknown param type '{}'", t.render()),
                line: w.span.line,
                col: w.span.col,
                is_error: true,
            });
        }
        env.insert(n.clone(), t.clone());
    }
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut has_return = false;
    check_stmts(
        p,
        &w.stmts,
        &mut env,
        &mut used,
        diags,
        &mut has_return,
        &w.ret,
    );
    // Preflight hint for the conservative-reservation failure class: concurrent
    // siblings each reserve their per-call output cap before dispatch, so a
    // parallel block whose caps sum above the workflow's max_output_tokens
    // fails loudly at runtime (by design — see the atomic-reservation security
    // tests). Surface it at check time instead of at execution.
    let mut budget_out_cap: Option<i64> = None;
    for st in &w.stmts {
        if let StmtKind::Budget(b) = &st.kind {
            budget_out_cap = b.max_output_tokens;
        }
    }
    warn_parallel_output_caps(&w.stmts, budget_out_cap, diags);
    if !has_return {
        diags.push(Diagnostic {
            code: "TYPE020".into(),
            message: format!("workflow '{}' has no return statement", w.name),
            line: w.span.line,
            col: w.span.col,
            is_error: true,
        });
    }
    for (name, _) in env.iter() {
        if let Some((pn, _)) = &w.param {
            if name == pn {
                continue;
            }
        }
        if !used.contains(name) {
            diags.push(Diagnostic {
                code: "WARN001".into(),
                message: format!(
                    "unused variable '{}' (may be removed by optimizer if pure)",
                    name
                ),
                line: w.span.line,
                col: w.span.col,
                is_error: false,
            });
        }
    }
}

fn check_expr_vars(
    e: &Expr,
    env: &BTreeMap<String, TypeExpr>,
    diags: &mut Vec<Diagnostic>,
    used: &mut BTreeSet<String>,
    span: Span,
) {
    let mut vars = Vec::new();
    collect_vars(e, &mut vars);
    for v in vars {
        used.insert(v.clone());
        if !env.contains_key(&v) {
            diags.push(Diagnostic {
                code: "TYPE030".into(),
                message: format!("undefined variable '{}'", v),
                line: span.line,
                col: span.col,
                is_error: true,
            });
        }
    }
    // validate field access against schema when base var has schema type
    validate_fields(e, env, diags, span);
}
fn validate_fields(
    e: &Expr,
    env: &BTreeMap<String, TypeExpr>,
    diags: &mut Vec<Diagnostic>,
    span: Span,
) {
    match e {
        Expr::Field(inner, field) => {
            if let Expr::Var(v) = &**inner {
                if let Some(t) = env.get(v) {
                    // unwrap Candidate/Verified
                    let base = unwrap(t);
                    // need program schemas: handled by caller via global? use heuristic: check via thread-local avoided;
                    // We validate in check_stmts Verify specially; here only flag on Text/Int fields.
                    if matches!(base.as_str(), "Text" | "Int" | "Float" | "Bool") {
                        diags.push(Diagnostic {
                            code: "TYPE031".into(),
                            message: format!(
                                "field access '.{}' on primitive '{}' ({})",
                                field,
                                v,
                                t.render()
                            ),
                            line: span.line,
                            col: span.col,
                            is_error: true,
                        });
                    }
                }
            }
            validate_fields(inner, env, diags, span);
        }
        Expr::BinOp(a, _, b) => {
            validate_fields(a, env, diags, span);
            validate_fields(b, env, diags, span);
        }
        Expr::Call(n, args) => {
            if !COMPUTE_BUILTINS.contains(&n.as_str()) && n != "env" && n != "env_optional" {
                diags.push(Diagnostic {
                    code: "TYPE032".into(),
                    message: format!(
                        "unknown compute builtin '{}' (allowed: {})",
                        n,
                        COMPUTE_BUILTINS.join(", ")
                    ),
                    line: span.line,
                    col: span.col,
                    is_error: true,
                });
            }
            for a in args {
                validate_fields(a, env, diags, span);
            }
        }
        Expr::List(a) => {
            for x in a {
                validate_fields(x, env, diags, span);
            }
        }
        _ => {}
    }
}
fn unwrap(t: &TypeExpr) -> String {
    match t {
        TypeExpr::Named(n, a) if (n == "Candidate" || n == "Verified") && a.len() == 1 => {
            a[0].base().to_string()
        }
        TypeExpr::Named(n, _) => n.clone(),
    }
}

/// Field validation needing Program (schemas). Called for verify asserts + return.
fn validate_fields_prog(
    p: &Program,
    e: &Expr,
    env: &BTreeMap<String, TypeExpr>,
    diags: &mut Vec<Diagnostic>,
    span: Span,
) {
    match e {
        Expr::Field(inner, field) => {
            if let Expr::Var(v) = &**inner {
                if let Some(t) = env.get(v) {
                    let base = unwrap(t);
                    if let Some(sc) = p.schema(&base) {
                        if !sc.fields.iter().any(|f| &f.name == field) {
                            diags.push(Diagnostic {
                                code: "TYPE033".into(),
                                message: format!("schema '{}' has no field '{}'", base, field),
                                line: span.line,
                                col: span.col,
                                is_error: true,
                            });
                        }
                    }
                }
            }
            validate_fields_prog(p, inner, env, diags, span);
        }
        Expr::BinOp(a, _, b) => {
            validate_fields_prog(p, a, env, diags, span);
            validate_fields_prog(p, b, env, diags, span);
        }
        Expr::Call(_, a) => {
            for x in a {
                validate_fields_prog(p, x, env, diags, span);
            }
        }
        Expr::List(a) => {
            for x in a {
                validate_fields_prog(p, x, env, diags, span);
            }
        }
        _ => {}
    }
}

fn infer_expr_type(e: &Expr, env: &BTreeMap<String, TypeExpr>, p: &Program) -> TypeExpr {
    match e {
        Expr::Text(_) | Expr::Env(_) | Expr::EnvOptional(_) => TypeExpr::named("Text"),
        Expr::Int(_) => TypeExpr::named("Int"),
        Expr::Float(_) => TypeExpr::named("Float"),
        Expr::Bool(_) => TypeExpr::named("Bool"),
        Expr::Var(v) => env
            .get(v)
            .cloned()
            .unwrap_or_else(|| TypeExpr::named("Json")),
        Expr::Field(inner, field) => {
            // Resolve the actual schema field type so returning `ticket.priority` as Int
            // type-checks instead of being rejected as Candidate<Ticket>.
            let base = unwrap(&infer_expr_type(inner, env, p));
            if let Some(sc) = p.schema(&base) {
                if let Some(f) = sc.fields.iter().find(|f| &f.name == field) {
                    return f.ty.clone();
                }
            }
            TypeExpr::named("Json")
        }
        Expr::Call(n, args) => match n.as_str() {
            "length" | "parse_int" | "clamp_int" | "count_words" => TypeExpr::named("Int"),
            // min/max/abs preserve Float-ness of their first argument (runtime
            // returns Float for float inputs instead of truncating to Int).
            "min" | "max" | "abs" => {
                let first_is_float = args
                    .first()
                    .map(|a| infer_expr_type(a, env, p).base() == "Float")
                    .unwrap_or(false);
                TypeExpr::named(if first_is_float { "Float" } else { "Int" })
            }
            "parse_float" => TypeExpr::named("Float"),
            "contains" => TypeExpr::named("Bool"),
            _ => TypeExpr::named("Text"),
        },
        Expr::BinOp(a, op, b) => match op.as_str() {
            ">=" | "<=" | "==" | "!=" | ">" | "<" | "&&" | "||" => TypeExpr::named("Bool"),
            "+" | "-" | "*" | "/" => {
                let ta = infer_expr_type(a, env, p);
                let tb = infer_expr_type(b, env, p);
                let (ba, bb) = (ta.base(), tb.base());
                if op == "+" && (ba == "Text" || bb == "Text") {
                    TypeExpr::named("Text")
                } else if ba == "Float" || bb == "Float" {
                    TypeExpr::named("Float")
                } else {
                    TypeExpr::named("Int")
                }
            }
            _ => TypeExpr::named("Json"),
        },
        Expr::List(items) => {
            let inner = items
                .first()
                .map(|x| infer_expr_type(x, env, p))
                .unwrap_or_else(|| TypeExpr::named("Json"));
            TypeExpr::Named("List".into(), vec![inner])
        }
    }
}

fn check_stmts(
    p: &Program,
    stmts: &[Stmt],
    env: &mut BTreeMap<String, TypeExpr>,
    used: &mut BTreeSet<String>,
    diags: &mut Vec<Diagnostic>,
    has_return: &mut bool,
    ret_ty: &TypeExpr,
) {
    for st in stmts {
        match &st.kind {
            StmtKind::Budget(b) => {
                if let Some(v) = b.max_input_tokens {
                    if v <= 0 {
                        diags.push(Diagnostic {
                            code: "TYPE051".into(),
                            message: format!("max_input_tokens must be positive (got {})", v),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if let Some(v) = b.max_output_tokens {
                    if v <= 0 {
                        diags.push(Diagnostic {
                            code: "TYPE052".into(),
                            message: format!("max_output_tokens must be positive (got {})", v),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if let Some(v) = b.max_model_calls {
                    if v < 0 {
                        diags.push(Diagnostic {
                            code: "TYPE053".into(),
                            message: format!("max_model_calls must be non-negative (got {})", v),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if let Some(v) = b.max_concurrency {
                    if v == 0 {
                        diags.push(Diagnostic {
                            code: "TYPE054".into(),
                            message: "max_concurrency must be at least 1".into(),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if let Some(t) = b.timeout_secs {
                    if !(t.is_finite() && t > 0.0) || t > 604_800.0 {
                        diags.push(Diagnostic {
                            code: "TYPE055".into(),
                            message: format!(
                                "timeout must be a positive finite duration of at most 604800s (7 days), got {}s",
                                t
                            ),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
            }
            StmtKind::Let(n, e) | StmtKind::ComputeLet(n, e) => {
                check_expr_vars(e, env, diags, used, st.span);
                validate_fields_prog(p, e, env, diags, st.span);
                if env.contains_key(n) {
                    diags.push(Diagnostic {
                        code: "TYPE040".into(),
                        message: format!("duplicate let '{}'", n),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                }
                env.insert(n.clone(), infer_expr_type(e, env, p));
            }
            StmtKind::InferLet {
                var,
                provider,
                input,
                output,
                fallback_provider,
                min_confidence,
                max_output_tokens,
                ..
            } => {
                if let Some(v) = max_output_tokens {
                    if *v <= 0 {
                        diags.push(Diagnostic {
                            code: "TYPE056".into(),
                            message: format!(
                                "infer max_output_tokens must be positive (got {})",
                                v
                            ),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if let Some(fb) = fallback_provider {
                    if p.provider(fb).is_none() {
                        diags.push(Diagnostic {
                            code: "TYPE046".into(),
                            message: format!("unknown fallback provider '{}'", fb),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if let Some(mc) = min_confidence {
                    if !(0.0..=1.0).contains(mc) {
                        diags.push(Diagnostic {
                            code: "TYPE047".into(),
                            message: format!("min_confidence {} outside [0.0, 1.0]", mc),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                    if fallback_provider.is_none() {
                        diags.push(Diagnostic {
                            code: "TYPE057".into(),
                            message: "min_confidence requires a fallback provider (otherwise the threshold can never trigger)"
                                .into(),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                    let has_numeric_confidence = p
                        .schema(output)
                        .map(|sc| {
                            sc.fields.iter().any(|f| {
                                f.name == "confidence" && matches!(f.ty.base(), "Float" | "Int")
                            })
                        })
                        .unwrap_or(false);
                    if !has_numeric_confidence {
                        diags.push(Diagnostic {
                            code: "TYPE058".into(),
                            message: format!(
                                "min_confidence requires output '{}' to be a schema with a numeric 'confidence' field",
                                output
                            ),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: true,
                        });
                    }
                }
                if p.provider(provider).is_none() {
                    diags.push(Diagnostic {
                        code: "TYPE041".into(),
                        message: format!("unknown provider '{}'", provider),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                }
                if p.schema(output).is_none() && !PRIMITIVES.contains(&output.as_str()) {
                    diags.push(Diagnostic {
                        code: "TYPE042".into(),
                        message: format!(
                            "infer output '{}' is not a defined schema or primitive",
                            output
                        ),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                }
                check_expr_vars(input, env, diags, used, st.span);
                env.insert(
                    var.clone(),
                    TypeExpr::Named("Candidate".into(), vec![TypeExpr::named(output)]),
                );
            }
            StmtKind::DecideLet {
                var,
                provider,
                input,
                choices,
            } => {
                if p.provider(provider).is_none() {
                    diags.push(Diagnostic {
                        code: "TYPE043".into(),
                        message: format!("unknown provider '{}'", provider),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                }
                if choices.is_empty() {
                    diags.push(Diagnostic {
                        code: "TYPE044".into(),
                        message: "decide requires at least one choice".into(),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                }
                check_expr_vars(input, env, diags, used, st.span);
                env.insert(var.clone(), TypeExpr::named("Text"));
            }
            StmtKind::ActLet { var, input, .. } => {
                check_expr_vars(input, env, diags, used, st.span);
                env.insert(var.clone(), TypeExpr::named("Json"));
            }
            StmtKind::Verify { target, asserts } => {
                if !env.contains_key(target) {
                    diags.push(Diagnostic {
                        code: "TYPE045".into(),
                        message: format!("verify target '{}' is undefined", target),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                }
                used.insert(target.clone());
                for a in asserts {
                    check_expr_vars(a, env, diags, used, st.span);
                    validate_fields_prog(p, a, env, diags, st.span);
                }
                // promote Candidate<T> -> Verified<T> after successful verify (type-level)
                if let Some(TypeExpr::Named(n, args)) = env.get(target).cloned() {
                    if n == "Candidate" && args.len() == 1 {
                        env.insert(
                            target.clone(),
                            TypeExpr::Named("Verified".into(), args.clone()),
                        );
                    }
                }
            }
            StmtKind::Parallel(inner) => {
                // parallel lets share env; check sequentially for scoping but DAG built in IR ignores order
                check_stmts(p, inner, env, used, diags, has_return, ret_ty);
            }
            StmtKind::Return(e) => {
                *has_return = true;
                check_expr_vars(e, env, diags, used, st.span);
                validate_fields_prog(p, e, env, diags, st.span);
                let rt = infer_expr_type(e, env, p);
                // allow Candidate<T>/Verified<T> -> T, and Var schema direct.
                let ok = types_compatible(&rt, ret_ty);
                if !ok {
                    diags.push(Diagnostic {
                        code: "TYPE050".into(),
                        message: format!(
                            "return type '{}' does not match declared '{}'",
                            rt.render(),
                            ret_ty.render()
                        ),
                        line: st.span.line,
                        col: st.span.col,
                        is_error: true,
                    });
                } else {
                    let TypeExpr::Named(n, args) = &rt;
                    if n == "Candidate" && args.len() == 1 {
                        diags.push(Diagnostic {
                            code: "WARN003".into(),
                            message: format!(
                                "returning unverified infer result Candidate<{}> as {}; only schema validation was checked - add a verify block to confirm domain semantics and enable JIT learning from this trace",
                                args[0].render(),
                                ret_ty.render()
                            ),
                            line: st.span.line,
                            col: st.span.col,
                            is_error: false,
                        });
                    }
                }
            }
        }
    }
}

pub fn types_compatible(got: &TypeExpr, want: &TypeExpr) -> bool {
    if got == want {
        return true;
    }
    // Candidate<T>/Verified<T> compatible with T
    match got {
        TypeExpr::Named(n, a) if (n == "Candidate" || n == "Verified") && a.len() == 1 => {
            &a[0] == want
        }
        _ => false,
    }
}

/// env()/env_optional() read external state anywhere inside an expression.
fn expr_has_env(e: &Expr) -> bool {
    match e {
        Expr::Env(_) | Expr::EnvOptional(_) => true,
        Expr::Field(inner, _) => expr_has_env(inner),
        Expr::Call(_, a) => a.iter().any(expr_has_env),
        Expr::BinOp(a, _, b) => expr_has_env(a) || expr_has_env(b),
        Expr::List(a) => a.iter().any(expr_has_env),
        _ => false,
    }
}

pub fn workflow_effects(w: &WorkflowDecl) -> BTreeSet<Effect> {
    let mut s = BTreeSet::new();
    fn walk(stmts: &[Stmt], s: &mut BTreeSet<Effect>) {
        for st in stmts {
            match &st.kind {
                StmtKind::ComputeLet(_, e) | StmtKind::Let(_, e) => {
                    s.insert(Effect::Pure);
                    // env reads are external state: deterministic given the
                    // environment, but not Pure in the effect lattice.
                    if expr_has_env(e) {
                        s.insert(Effect::Read);
                    }
                }
                StmtKind::Verify { asserts, .. } => {
                    s.insert(Effect::Pure);
                    if asserts.iter().any(|a| expr_has_env(a)) {
                        s.insert(Effect::Read);
                    }
                }
                StmtKind::InferLet { .. } => {
                    s.insert(Effect::Inference);
                    s.insert(Effect::Network);
                }
                StmtKind::DecideLet { .. } => {
                    s.insert(Effect::Inference);
                    s.insert(Effect::Network);
                }
                StmtKind::ActLet { .. } => {
                    // Conservative: external actions are writes and may be irreversible.
                    // The optimizer never merges, reorders, or removes them.
                    s.insert(Effect::ToolCall);
                    s.insert(Effect::Io);
                    s.insert(Effect::Irreversible);
                }
                StmtKind::Parallel(inner) => walk(inner, s),
                _ => {}
            }
        }
    }
    walk(&w.stmts, &mut s);
    if s.is_empty() {
        s.insert(Effect::Pure);
    }
    s
}
/// Sum of effective per-call output caps demanded by a parallel block:
/// per-infer overrides, else the workflow budget cap (mirrors the runtime's
/// `node.max_output_tokens.or(budget)`); each `decide` reserves a fixed
/// 64-token cap per call (complete_choice).
fn parallel_infer_cap_sum(stmts: &[Stmt], budget_cap: i64) -> i64 {
    let mut sum = 0i64;
    for st in stmts {
        match &st.kind {
            StmtKind::InferLet {
                max_output_tokens, ..
            } => sum += max_output_tokens.unwrap_or(budget_cap),
            StmtKind::DecideLet { .. } => sum += 64,
            StmtKind::Parallel(inner) => sum += parallel_infer_cap_sum(inner, budget_cap),
            _ => {}
        }
    }
    sum
}

fn warn_parallel_output_caps(
    stmts: &[Stmt],
    budget_cap: Option<i64>,
    diags: &mut Vec<Diagnostic>,
) {
    let cap = match budget_cap {
        Some(c) => c,
        None => return,
    };
    for st in stmts {
        if let StmtKind::Parallel(inner) = &st.kind {
            let sum = parallel_infer_cap_sum(inner, cap);
            if sum > cap {
                diags.push(Diagnostic {
                    code: "WARN004".into(),
                    message: format!(
                        "parallel block: per-call output caps sum to {} but max_output_tokens is {} — concurrent siblings reserve their cap before dispatch, so the budget must cover the sum; add per-infer max_output_tokens (or raise the budget) or inference fails loudly at runtime",
                        sum, cap
                    ),
                    line: st.span.line,
                    col: st.span.col,
                    is_error: false,
                });
            }
            warn_parallel_output_caps(inner, budget_cap, diags);
        }
    }
}

pub fn effect_name(e: Effect) -> &'static str {
    match e {
        Effect::Pure => "Pure",
        Effect::Read => "Read",
        Effect::Inference => "Inference",
        Effect::Io => "IO",
        Effect::ToolCall => "ToolCall",
        Effect::StateMutation => "StateMutation",
        Effect::Random => "Random",
        Effect::Network => "Network",
        Effect::Irreversible => "Irreversible",
    }
}
