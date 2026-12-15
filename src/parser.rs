use crate::ast::*;
use crate::lexer::{lex, Tok, Token};
use anyhow::{anyhow, Result};

pub struct Parser {
    toks: Vec<Token>,
    pos: usize,
}
impl Parser {
    pub fn new(src: &str) -> Result<Self> {
        Ok(Self {
            toks: lex(src)?,
            pos: 0,
        })
    }
    fn peek(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }
    fn next(&mut self) -> Token {
        let t = self.toks[self.pos.min(self.toks.len() - 1)].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }
    fn span(&self) -> Span {
        self.peek().span
    }
    fn err<T>(&self, code: &str, msg: &str) -> Result<T> {
        let s = self.peek().span;
        Err(anyhow!(
            "{}:{}:{}: {} {:?}",
            code,
            s.line,
            s.col,
            msg,
            self.peek().tok
        ))
    }
    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().tok, Tok::Ident(s) if s == kw)
    }
    fn is_sym(&self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Sym(x) if x == s)
    }
    fn eat_sym(&mut self, s: &str) -> bool {
        if self.is_sym(s) {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect_kw(&mut self, kw: &str) -> Result<Span> {
        if self.is_kw(kw) {
            Ok(self.next().span)
        } else {
            self.err("PARSE001", &format!("expected '{}'", kw))
        }
    }
    fn expect_sym(&mut self, s: &str) -> Result<Span> {
        if self.is_sym(s) {
            Ok(self.next().span)
        } else {
            self.err("PARSE002", &format!("expected '{}'", s))
        }
    }
    fn expect_ident(&mut self) -> Result<(String, Span)> {
        match self.peek().tok.clone() {
            Tok::Ident(s) => {
                let sp = self.next().span;
                Ok((s, sp))
            }
            _ => self.err("PARSE003", "expected identifier"),
        }
    }
    fn expect_str(&mut self) -> Result<String> {
        match self.peek().tok.clone() {
            Tok::Str(s) => {
                self.next();
                Ok(s)
            }
            _ => self.err("PARSE004", "expected string literal"),
        }
    }

    pub fn parse_program(&mut self) -> Result<Program> {
        let mut p = Program::default();
        while !matches!(self.peek().tok, Tok::Eof) {
            if self.is_kw("provider") {
                p.providers.push(self.parse_provider()?);
            } else if self.is_kw("enum") {
                p.enums.push(self.parse_enum()?);
            } else if self.is_kw("schema") {
                p.schemas.push(self.parse_schema()?);
            } else if self.is_kw("workflow") {
                p.workflows.push(self.parse_workflow()?);
            } else {
                return self.err("PARSE005", "expected provider, schema, or workflow");
            }
        }
        Ok(p)
    }
    fn parse_provider(&mut self) -> Result<ProviderDecl> {
        let sp = self.expect_kw("provider")?;
        let (name, _) = self.expect_ident()?;
        self.expect_sym("=")?;
        self.expect_kw("openai_compatible")?;
        self.expect_sym("{")?;
        let mut fields = Vec::new();
        while !self.is_sym("}") {
            let (fname, fsp) = self.expect_ident()?;
            self.expect_sym(":")?;
            let v = self.parse_expr()?;
            fields.push(ProviderField {
                name: fname,
                value: v,
                span: fsp,
            });
        }
        self.expect_sym("}")?;
        Ok(ProviderDecl {
            name,
            fields,
            span: sp,
        })
    }
    fn parse_enum(&mut self) -> Result<EnumDecl> {
        let sp = self.expect_kw("enum")?;
        let (name, _) = self.expect_ident()?;
        self.expect_sym("{")?;
        let mut values = Vec::new();
        while !self.is_sym("}") {
            let (v, _) = self.expect_ident()?;
            values.push(v);
        }
        self.expect_sym("}")?;
        Ok(EnumDecl {
            name,
            values,
            span: sp,
        })
    }
    fn parse_signed_num(&mut self) -> Result<f64> {
        let mut neg = false;
        if self.is_sym("-") {
            self.next();
            neg = true;
        }
        match self.peek().tok.clone() {
            Tok::Int(i) => {
                self.next();
                Ok(if neg { -(i as f64) } else { i as f64 })
            }
            Tok::Float(f) => {
                self.next();
                Ok(if neg { -f } else { f })
            }
            _ => self.err("PARSE016", "expected number"),
        }
    }
    fn parse_schema(&mut self) -> Result<SchemaDecl> {
        let sp = self.expect_kw("schema")?;
        let (name, _) = self.expect_ident()?;
        self.expect_sym("{")?;
        let mut fields = Vec::new();
        while !self.is_sym("}") {
            let (fname, fsp) = self.expect_ident()?;
            self.expect_sym(":")?;
            let ty = self.parse_type()?;
            let bounds = if self.eat_sym("[") {
                let lo = self.parse_signed_num()?;
                self.expect_sym(",")?;
                let hi = self.parse_signed_num()?;
                self.expect_sym("]")?;
                Some((lo, hi))
            } else {
                None
            };
            fields.push(SchemaField {
                name: fname,
                ty,
                bounds,
                span: fsp,
            });
        }
        self.expect_sym("}")?;
        Ok(SchemaDecl {
            name,
            fields,
            span: sp,
        })
    }
    fn parse_type(&mut self) -> Result<TypeExpr> {
        let (name, _) = self.expect_ident()?;
        let mut args = Vec::new();
        if self.eat_sym("<") {
            loop {
                args.push(self.parse_type()?);
                if self.eat_sym(",") {
                    continue;
                }
                break;
            }
            self.expect_sym(">")?;
        }
        Ok(TypeExpr::Named(name, args))
    }
    fn parse_workflow(&mut self) -> Result<WorkflowDecl> {
        let sp = self.expect_kw("workflow")?;
        let (name, _) = self.expect_ident()?;
        self.expect_sym("(")?;
        let param = if self.is_sym(")") {
            None
        } else {
            let (pn, _) = self.expect_ident()?;
            self.expect_sym(":")?;
            let pt = self.parse_type()?;
            Some((pn, pt))
        };
        self.expect_sym(")")?;
        self.expect_sym("->")?;
        let ret = self.parse_type()?;
        self.expect_sym("{")?;
        let stmts = self.parse_stmts()?;
        self.expect_sym("}")?;
        Ok(WorkflowDecl {
            name,
            param,
            ret,
            stmts,
            span: sp,
        })
    }
    fn parse_stmts(&mut self) -> Result<Vec<Stmt>> {
        let mut out = Vec::new();
        while !self.is_sym("}") && !matches!(self.peek().tok, Tok::Eof) {
            out.push(self.parse_stmt()?);
        }
        Ok(out)
    }
    fn parse_budget(&mut self) -> Result<Budget> {
        self.expect_kw("budget")?;
        self.expect_sym("{")?;
        let mut b = Budget {
            max_model_calls: None,
            max_input_tokens: None,
            max_output_tokens: None,
            timeout_secs: None,
            max_concurrency: None,
        };
        while !self.is_sym("}") {
            let (f, _) = self.expect_ident()?;
            self.expect_sym(":")?;
            match f.as_str() {
                "max_output_tokens" => {
                    b.max_output_tokens = Some(self.parse_int()?);
                }
                "max_input_tokens" => {
                    b.max_input_tokens = Some(self.parse_int()?);
                }
                "max_model_calls" => {
                    b.max_model_calls = Some(self.parse_int()?);
                }
                "max_concurrency" => {
                    b.max_concurrency = Some(self.parse_int()? as usize);
                }
                "timeout" => {
                    let v = self.parse_int()?;
                    let (unit, _) = self.expect_ident()?;
                    if unit != "s" && unit != "ms" {
                        return self.err("PARSE006", "timeout unit must be s or ms");
                    }
                    if v <= 0 {
                        return self.err("PARSE009", "timeout must be positive");
                    }
                    // Keep sub-second precision: `timeout: 500ms` must not truncate to 0.
                    b.timeout_secs = Some(if unit == "ms" {
                        v as f64 / 1000.0
                    } else {
                        v as f64
                    });
                }
                _ => return self.err("PARSE007", &format!("unknown budget field '{}'", f)),
            }
        }
        self.expect_sym("}")?;
        Ok(b)
    }
    fn parse_int(&mut self) -> Result<i64> {
        match self.peek().tok.clone() {
            Tok::Int(i) => {
                self.next();
                Ok(i)
            }
            _ => self.err("PARSE008", "expected integer"),
        }
    }
    fn parse_stmt(&mut self) -> Result<Stmt> {
        let sp = self.span();
        if self.is_kw("budget") {
            let b = self.parse_budget()?;
            return Ok(Stmt {
                kind: StmtKind::Budget(b),
                span: sp,
            });
        }
        if self.is_kw("parallel") {
            self.next();
            self.expect_sym("{")?;
            let inner = self.parse_stmts()?;
            self.expect_sym("}")?;
            return Ok(Stmt {
                kind: StmtKind::Parallel(inner),
                span: sp,
            });
        }
        if self.is_kw("verify") {
            self.next();
            let (target, _) = self.expect_ident()?;
            self.expect_sym("{")?;
            let mut asserts = Vec::new();
            while !self.is_sym("}") {
                self.expect_kw("assert")?;
                // assert may be: expr (comparison)  -- parse_expr handles binops
                asserts.push(self.parse_expr()?);
            }
            self.expect_sym("}")?;
            return Ok(Stmt {
                kind: StmtKind::Verify { target, asserts },
                span: sp,
            });
        }
        if self.is_kw("return") {
            self.next();
            let e = self.parse_expr()?;
            return Ok(Stmt {
                kind: StmtKind::Return(e),
                span: sp,
            });
        }
        if self.is_kw("let") {
            self.next();
            let (var, _) = self.expect_ident()?;
            self.expect_sym("=")?;
            if self.is_kw("compute") {
                self.next();
                let e = self.parse_expr()?;
                return Ok(Stmt {
                    kind: StmtKind::ComputeLet(var, e),
                    span: sp,
                });
            }
            if self.is_kw("infer") {
                self.next();
                let (provider, _) = self.expect_ident()?;
                self.expect_sym("{")?;
                let mut input = Expr::Text(String::new());
                let mut instruction = String::new();
                let mut output = String::new();
                let mut temperature = 0.0f64;
                let mut max_out: Option<i64> = None;
                let mut fallback_provider: Option<String> = None;
                let mut min_confidence: Option<f64> = None;
                while !self.is_sym("}") {
                    let (f, _) = self.expect_ident()?;
                    self.expect_sym(":")?;
                    match f.as_str() {
                        "input" => input = self.parse_expr()?,
                        "instruction" => instruction = self.expect_str()?,
                        "output" => {
                            let (o, _) = self.expect_ident()?;
                            output = o;
                        }
                        "temperature" => {
                            temperature = match self.peek().tok.clone() {
                                Tok::Float(v) => {
                                    self.next();
                                    v
                                }
                                Tok::Int(i) => {
                                    self.next();
                                    i as f64
                                }
                                _ => return self.err("PARSE009", "expected number"),
                            };
                        }
                        "max_output_tokens" => max_out = Some(self.parse_int()?),
                        "fallback" => {
                            let (fb, _) = self.expect_ident()?;
                            fallback_provider = Some(fb);
                        }
                        "min_confidence" => {
                            min_confidence = Some(match self.peek().tok.clone() {
                                Tok::Float(v) => {
                                    self.next();
                                    v
                                }
                                Tok::Int(i) => {
                                    self.next();
                                    i as f64
                                }
                                _ => {
                                    return self
                                        .err("PARSE017", "expected number for min_confidence")
                                }
                            });
                        }
                        _ => return self.err("PARSE010", &format!("unknown infer field '{}'", f)),
                    }
                }
                self.expect_sym("}")?;
                return Ok(Stmt {
                    kind: StmtKind::InferLet {
                        var,
                        provider,
                        input,
                        instruction,
                        output,
                        temperature,
                        max_output_tokens: max_out,
                        fallback_provider,
                        min_confidence,
                    },
                    span: sp,
                });
            }
            if self.is_kw("decide") {
                self.next();
                let (provider, _) = self.expect_ident()?;
                self.expect_sym("{")?;
                let mut input = Expr::Text(String::new());
                let mut choices = Vec::new();
                while !self.is_sym("}") {
                    let (f, _) = self.expect_ident()?;
                    self.expect_sym(":")?;
                    match f.as_str() {
                        "input" => input = self.parse_expr()?,
                        "choices" => {
                            self.expect_sym("[")?;
                            while !self.is_sym("]") {
                                choices.push(self.expect_str()?);
                                if !self.eat_sym(",") {
                                    break;
                                }
                            }
                            self.expect_sym("]")?;
                        }
                        _ => return self.err("PARSE011", &format!("unknown decide field '{}'", f)),
                    }
                }
                self.expect_sym("}")?;
                return Ok(Stmt {
                    kind: StmtKind::DecideLet {
                        var,
                        provider,
                        input,
                        choices,
                    },
                    span: sp,
                });
            }
            if self.is_kw("act") {
                self.next();
                let (first, _) = self.expect_ident()?;
                let mut tool = first;
                while self.eat_sym(".") {
                    let (seg, _) = self.expect_ident()?;
                    tool.push('.');
                    tool.push_str(&seg);
                }
                self.expect_sym("{")?;
                let mut input = Expr::Text(String::new());
                let mut approval = "none".to_string();
                let mut idem: Option<Expr> = None;
                while !self.is_sym("}") {
                    let (f, _) = self.expect_ident()?;
                    self.expect_sym(":")?;
                    match f.as_str() {
                        "input" => input = self.parse_expr()?,
                        "approval" => {
                            let (a, _) = self.expect_ident()?;
                            approval = a;
                        }
                        "idempotency_key" => idem = Some(self.parse_expr()?),
                        _ => return self.err("PARSE012", &format!("unknown act field '{}'", f)),
                    }
                }
                self.expect_sym("}")?;
                return Ok(Stmt {
                    kind: StmtKind::ActLet {
                        var,
                        tool,
                        input,
                        approval,
                        idempotency_key: idem,
                    },
                    span: sp,
                });
            }
            let e = self.parse_expr()?;
            return Ok(Stmt {
                kind: StmtKind::Let(var, e),
                span: sp,
            });
        }
        self.err(
            "PARSE013",
            "expected statement (let, budget, verify, return, parallel)",
        )
    }
    fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_or()
    }
    fn parse_or(&mut self) -> Result<Expr> {
        let mut l = self.parse_and()?;
        while self.is_sym("||") {
            self.next();
            let r = self.parse_and()?;
            l = Expr::BinOp(Box::new(l), "||".into(), Box::new(r));
        }
        Ok(l)
    }
    fn parse_and(&mut self) -> Result<Expr> {
        let mut l = self.parse_cmp()?;
        while self.is_sym("&&") {
            self.next();
            let r = self.parse_cmp()?;
            l = Expr::BinOp(Box::new(l), "&&".into(), Box::new(r));
        }
        Ok(l)
    }
    fn parse_cmp(&mut self) -> Result<Expr> {
        let mut l = self.parse_add()?;
        loop {
            let op = match &self.peek().tok {
                Tok::Sym(s) if [">=", "<=", "==", "!=", ">", "<"].contains(&s.as_str()) => {
                    s.clone()
                }
                _ => break,
            };
            self.next();
            let r = self.parse_add()?;
            l = Expr::BinOp(Box::new(l), op, Box::new(r));
        }
        Ok(l)
    }
    fn parse_add(&mut self) -> Result<Expr> {
        let mut l = self.parse_mul()?;
        loop {
            let op = match &self.peek().tok {
                Tok::Sym(s) if s == "+" || s == "-" => s.clone(),
                _ => break,
            };
            self.next();
            let r = self.parse_mul()?;
            l = Expr::BinOp(Box::new(l), op, Box::new(r));
        }
        Ok(l)
    }
    fn parse_mul(&mut self) -> Result<Expr> {
        let mut l = self.parse_atom()?;
        loop {
            let op = match &self.peek().tok {
                Tok::Sym(s) if s == "*" || s == "/" => s.clone(),
                _ => break,
            };
            self.next();
            let r = self.parse_atom()?;
            l = Expr::BinOp(Box::new(l), op, Box::new(r));
        }
        Ok(l)
    }
    fn parse_atom(&mut self) -> Result<Expr> {
        let t = self.peek().clone();
        match t.tok.clone() {
            Tok::Str(s) => {
                self.next();
                Ok(Expr::Text(s))
            }
            Tok::Int(i) => {
                self.next();
                Ok(Expr::Int(i))
            }
            Tok::Float(f) => {
                self.next();
                Ok(Expr::Float(f))
            }
            Tok::Ident(name) => {
                if name == "true" {
                    self.next();
                    return Ok(Expr::Bool(true));
                }
                if name == "false" {
                    self.next();
                    return Ok(Expr::Bool(false));
                }
                if name == "env" || name == "env_optional" {
                    self.next();
                    self.expect_sym("(")?;
                    let v = self.expect_str()?;
                    self.expect_sym(")")?;
                    return Ok(if name == "env" {
                        Expr::Env(v)
                    } else {
                        Expr::EnvOptional(v)
                    });
                }
                self.next();
                if self.is_sym("(") {
                    self.next();
                    let mut args = Vec::new();
                    if !self.is_sym(")") {
                        loop {
                            args.push(self.parse_expr()?);
                            if !self.eat_sym(",") {
                                break;
                            }
                        }
                    }
                    self.expect_sym(")")?;
                    let mut e = Expr::Call(name, args);
                    while self.eat_sym(".") {
                        let (f, _) = self.expect_ident()?;
                        e = Expr::Field(Box::new(e), f);
                    }
                    return Ok(e);
                }
                let mut e = Expr::Var(name);
                while self.eat_sym(".") {
                    let (f, _) = self.expect_ident()?;
                    e = Expr::Field(Box::new(e), f);
                }
                Ok(e)
            }
            Tok::Sym(s) if s == "[" => {
                self.next();
                let mut elems = Vec::new();
                if !self.is_sym("]") {
                    loop {
                        elems.push(self.parse_expr()?);
                        if !self.eat_sym(",") {
                            break;
                        }
                    }
                }
                self.expect_sym("]")?;
                Ok(Expr::List(elems))
            }
            Tok::Sym(s) if s == "(" => {
                self.next();
                let e = self.parse_expr()?;
                self.expect_sym(")")?;
                Ok(e)
            }
            Tok::Sym(s) if s == "-" => {
                self.next();
                // unary minus on number literal
                match self.peek().tok.clone() {
                    Tok::Int(i) => {
                        self.next();
                        Ok(Expr::Int(-i))
                    }
                    Tok::Float(f) => {
                        self.next();
                        Ok(Expr::Float(-f))
                    }
                    _ => self.err("PARSE014", "expected number after '-'"),
                }
            }
            _ => self.err("PARSE015", "expected expression"),
        }
    }
}

pub fn parse(src: &str) -> Result<Program> {
    Parser::new(src)?.parse_program()
}
