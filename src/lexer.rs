use crate::ast::Span;
use anyhow::{anyhow, Result};

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    Sym(String),
    Eof,
}
#[derive(Debug, Clone)]
pub struct Token {
    pub tok: Tok,
    pub span: Span,
}

pub fn lex(src: &str) -> Result<Vec<Token>> {
    // Strip a leading UTF-8 BOM: Windows editors/PowerShell routinely write
    // .ast files with one, and it otherwise lexes as Sym("\u{feff}") ->
    // PARSE005 at 1:1. Stripping here covers every entry point (CLI, daemon,
    // LSP, library); files without a BOM are unaffected.
    let src = src.trim_start_matches('\u{feff}');
    let b: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut out = Vec::new();
    let multi = ["->", ">=", "<=", "==", "!=", "&&", "||"];
    while i < b.len() {
        let c = b[i];
        if c == '\n' {
            line += 1;
            col = 1;
            i += 1;
            continue;
        }
        if c.is_whitespace() {
            col += 1;
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' {
                i += 1;
                col += 1;
            }
            continue;
        }
        let start_col = col;
        if c.is_ascii_alphabetic() || c == '_' {
            let mut s = String::new();
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == '_') {
                s.push(b[i]);
                i += 1;
                col += 1;
            }
            out.push(Token {
                tok: Tok::Ident(s),
                span: Span::new(line, start_col),
            });
            continue;
        }
        if c.is_ascii_digit() {
            let mut s = String::new();
            let mut is_float = false;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == '.') {
                if b[i] == '.' {
                    // duration / float only if digit follows
                    if i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                        is_float = true;
                    } else {
                        break;
                    }
                }
                s.push(b[i]);
                i += 1;
                col += 1;
            }
            // duration suffix e.g. 20s handled by parser via following ident; keep number pure
            let tok = if is_float {
                Tok::Float(
                    s.parse::<f64>()
                        .map_err(|_| anyhow!("LEX001 invalid float at {}:{}", line, start_col))?,
                )
            } else {
                Tok::Int(
                    s.parse::<i64>()
                        .map_err(|_| anyhow!("LEX001 invalid int at {}:{}", line, start_col))?,
                )
            };
            out.push(Token {
                tok,
                span: Span::new(line, start_col),
            });
            continue;
        }
        if c == '"' {
            i += 1;
            col += 1;
            let mut s = String::new();
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' && i + 1 < b.len() {
                    i += 1;
                    col += 1;
                    match b[i] {
                        'n' => s.push('\n'),
                        't' => s.push('\t'),
                        _ => s.push(b[i]),
                    }
                    i += 1;
                    col += 1;
                } else {
                    s.push(b[i]);
                    if b[i] == '\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                    i += 1;
                }
            }
            if i >= b.len() {
                return Err(anyhow!(
                    "LEX002 unterminated string at {}:{}",
                    line,
                    start_col
                ));
            }
            i += 1;
            col += 1;
            out.push(Token {
                tok: Tok::Str(s),
                span: Span::new(line, start_col),
            });
            continue;
        }
        let two: String = if i + 1 < b.len() {
            format!("{}{}", b[i], b[i + 1])
        } else {
            String::new()
        };
        if multi.contains(&two.as_str()) {
            out.push(Token {
                tok: Tok::Sym(two),
                span: Span::new(line, start_col),
            });
            i += 2;
            col += 2;
            continue;
        }
        out.push(Token {
            tok: Tok::Sym(c.to_string()),
            span: Span::new(line, start_col),
        });
        i += 1;
        col += 1;
    }
    out.push(Token {
        tok: Tok::Eof,
        span: Span::new(line, col),
    });
    Ok(out)
}
