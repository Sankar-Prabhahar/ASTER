pub mod ast;
pub mod checker;
pub mod ir;
pub mod jit;
pub mod lexer;
pub mod optimizer;
pub mod parser;
pub mod provider;
pub mod runtime;
pub mod trace;
pub mod value;

/// Single source of truth for the runtime/artifact version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn compile_source(src: &str) -> anyhow::Result<(ast::Program, Vec<checker::Diagnostic>)> {
    let prog = parser::parse(src)?;
    let diags = checker::check_program(&prog);
    Ok((prog, diags))
}
pub fn has_errors(diags: &[checker::Diagnostic]) -> bool {
    diags.iter().any(|d| d.is_error)
}
