//! Small, dependency-free math expression parser and evaluator.
//!
//! Supports numbers (including scientific notation), parameters/variables,
//! constants (`pi`, `e`, `tau`), unary/binary operators and a set of common
//! math functions. Used by the parameter table, geometry dimensions, material
//! properties, physics sources, boundary conditions, probes and cut lines.

use std::cell::RefCell;
use std::collections::HashMap;

/// A compiled user-defined function (COMSOL 全局定义 › 函数).
#[derive(Clone)]
struct UserFunction {
    name: String,
    args: Vec<String>,
    body: Expr,
}

thread_local! {
    static USER_FUNCTIONS: RefCell<Vec<UserFunction>> = const { RefCell::new(Vec::new()) };
    static CALL_DEPTH: RefCell<u32> = const { RefCell::new(0) };
}

/// Install user-defined functions for the current thread. A function whose
/// body does not parse is skipped; calling it falls through to the built-ins.
pub fn set_user_functions(funcs: &[(String, Vec<String>, String)]) {
    let mut compiled = Vec::new();
    for (name, args, body) in funcs {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let Ok(ast) = parse(body) else { continue };
        compiled.push(UserFunction {
            name: name.to_ascii_lowercase(),
            args: args.iter().map(|a| a.trim().to_owned()).collect(),
            body: ast,
        });
    }
    USER_FUNCTIONS.with(|f| *f.borrow_mut() = compiled);
}

/// Remove every user-defined function from the current thread.
pub fn clear_user_functions() {
    USER_FUNCTIONS.with(|f| f.borrow_mut().clear());
}

fn has_user_function(name: &str, arity: usize) -> bool {
    let lower = name.to_ascii_lowercase();
    USER_FUNCTIONS.with(|f| {
        f.borrow()
            .iter()
            .any(|u| u.name == lower && u.args.len() == arity)
    })
}

fn call_user_function(name: &str, vals: &[f64]) -> Option<Result<f64, String>> {
    let lower = name.to_ascii_lowercase();
    let func = USER_FUNCTIONS.with(|f| {
        f.borrow()
            .iter()
            .find(|u| u.name == lower && u.args.len() == vals.len())
            .cloned()
    })?;
    let depth = CALL_DEPTH.with(|d| {
        let mut d = d.borrow_mut();
        *d += 1;
        *d
    });
    if depth > 32 {
        CALL_DEPTH.with(|d| *d.borrow_mut() -= 1);
        return Some(Err(format!("函数 {name} 的调用层数过深（可能有循环引用）")));
    }
    let pairs: Vec<(&str, f64)> = func.args.iter().map(|s| s.as_str()).zip(vals.iter().copied()).collect();
    let out = eval_ast(&func.body, &mut |n| {
        pairs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(n.trim()))
            .map(|(_, v)| *v)
            .or_else(|| builtin_constant(n))
    });
    CALL_DEPTH.with(|d| *d.borrow_mut() -= 1);
    Some(out)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Var(String),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

/// Collect all variable identifiers referenced in an AST (excluding function call names).
pub fn collect_vars(ast: &Expr, out: &mut std::collections::HashSet<String>) {
    match ast {
        Expr::Num(_) => {}
        Expr::Var(name) => {
            out.insert(name.clone());
        }
        Expr::Neg(inner) | Expr::Not(inner) => collect_vars(inner, out),
        Expr::Bin(_, a, b) => {
            collect_vars(a, out);
            collect_vars(b, out);
        }
        Expr::Call(_, args) => {
            for arg in args {
                collect_vars(arg, out);
            }
        }
    }
}

/// Render an expression AST as LaTeX (used for the live formula preview in the
/// function / variable / source editors).
pub fn to_latex(ast: &Expr) -> String {
    let mut out = String::new();
    write_latex(ast, &mut out);
    out
}

fn write_latex(ast: &Expr, out: &mut String) {
    match ast {
        Expr::Num(v) => {
            if v.fract() == 0.0 && v.abs() < 1e15 {
                out.push_str(&format!("{}", *v as i64));
            } else {
                out.push_str(&format!("{v}"));
            }
        }
        Expr::Var(name) => {
            // T_inf -> T_{\mathrm{inf}}; single letters stay as-is.
            out.push_str(&format_ident_latex(name));
        }
        Expr::Neg(inner) => {
            out.push('-');
            let need_parens = matches!(
                inner.as_ref(),
                Expr::Bin(
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::Eq
                        | BinOp::Ne
                        | BinOp::And
                        | BinOp::Or,
                    _,
                    _
                ) | Expr::Neg(_)
                    | Expr::Not(_)
            );
            write_wrapped(inner, need_parens, out);
        }
        Expr::Not(inner) => {
            out.push_str(r"
eg ");
            let need_parens = matches!(inner.as_ref(), Expr::Bin(_, _, _));
            write_wrapped(inner, need_parens, out);
        }
        Expr::Bin(op, a, b) => match op {
            BinOp::Add => {
                write_latex(a, out);
                out.push_str(" + ");
                write_wrapped(b, matches!(b.as_ref(), Expr::Neg(_)), out);
            }
            BinOp::Sub => {
                write_latex(a, out);
                out.push_str(" - ");
                let rhs_parens = matches!(
                    b.as_ref(),
                    Expr::Bin(BinOp::Add | BinOp::Sub, _, _) | Expr::Neg(_)
                );
                write_wrapped(b, rhs_parens, out);
            }
            BinOp::Mul => {
                let lhs_parens = matches!(a.as_ref(), Expr::Bin(BinOp::Add | BinOp::Sub, _, _));
                let rhs_parens = matches!(
                    b.as_ref(),
                    Expr::Bin(BinOp::Add | BinOp::Sub | BinOp::Rem, _, _) | Expr::Neg(_)
                );
                write_wrapped(a, lhs_parens, out);
                out.push_str(" \\cdot ");
                write_wrapped(b, rhs_parens, out);
            }
            BinOp::Div => {
                out.push_str("\\frac{");
                write_latex(a, out);
                out.push_str("}{");
                write_latex(b, out);
                out.push('}');
            }
            BinOp::Rem => {
                let lhs_parens = matches!(a.as_ref(), Expr::Bin(BinOp::Add | BinOp::Sub, _, _));
                let rhs_parens = matches!(
                    b.as_ref(),
                    Expr::Bin(BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Rem, _, _)
                        | Expr::Neg(_)
                );
                write_wrapped(a, lhs_parens, out);
                out.push_str(r"\,\mathrm{mod}\,");
                write_wrapped(b, rhs_parens, out);
            }
            BinOp::Pow => {
                let base_parens =
                    matches!(a.as_ref(), Expr::Bin(_, _, _) | Expr::Neg(_) | Expr::Not(_));
                out.push('{');
                write_wrapped(a, base_parens, out);
                out.push_str("}^{");
                write_latex(b, out);
                out.push('}');
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                let sym = match op {
                    BinOp::Lt => " < ",
                    BinOp::Le => r" \le ",
                    BinOp::Gt => " > ",
                    BinOp::Ge => r" \ge ",
                    BinOp::Eq => " = ",
                    BinOp::Ne => r" 
e ",
                    _ => unreachable!(),
                };
                write_latex(a, out);
                out.push_str(sym);
                write_latex(b, out);
            }
            BinOp::And => {
                let lp = matches!(a.as_ref(), Expr::Bin(BinOp::Or, _, _));
                let rp = matches!(b.as_ref(), Expr::Bin(BinOp::Or, _, _));
                write_wrapped(a, lp, out);
                out.push_str(r" \land ");
                write_wrapped(b, rp, out);
            }
            BinOp::Or => {
                write_latex(a, out);
                out.push_str(r" \lor ");
                write_latex(b, out);
            }
        },
        Expr::Call(name, args) => {
            if has_user_function(name, args.len()) {
                out.push_str(&format_ident_latex(name));
                out.push('(');
                write_arg_list(args, out);
                out.push(')');
                return;
            }
            match name.as_str() {
                "sqrt" => {
                    out.push_str(r"\sqrt{");
                    write_arg_list(args, out);
                    out.push('}');
                }
                "abs" if args.len() == 1 => {
                    out.push_str(r"\left|");
                    write_latex(&args[0], out);
                    out.push_str(r"\right|");
                }
                "log10" => {
                    out.push_str(r"\log_{10}(");
                    write_arg_list(args, out);
                    out.push(')');
                }
                "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
                | "ln" | "log" | "exp" | "min" | "max" => {
                    let cmd = match name.as_str() {
                        "sin" => r"\sin",
                        "cos" => r"\cos",
                        "tan" => r"\tan",
                        "asin" => r"\arcsin",
                        "acos" => r"\arccos",
                        "atan" => r"\arctan",
                        "sinh" => r"\sinh",
                        "cosh" => r"\cosh",
                        "tanh" => r"\tanh",
                        "ln" => r"\ln",
                        "log" => r"\log",
                        "exp" => r"\exp",
                        "min" => r"\min",
                        "max" => r"\max",
                        _ => unreachable!(),
                    };
                    out.push_str(cmd);
                    out.push('(');
                    write_arg_list(args, out);
                    out.push(')');
                }
                _ => {
                    out.push_str(&format_ident_latex(name));
                    out.push('(');
                    write_arg_list(args, out);
                    out.push(')');
                }
            }
        }
    }
}

fn write_wrapped(expr: &Expr, parens: bool, out: &mut String) {
    if parens {
        out.push('(');
        write_latex(expr, out);
        out.push(')');
    } else {
        write_latex(expr, out);
    }
}

fn write_arg_list(args: &[Expr], out: &mut String) {
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_latex(a, out);
    }
}

fn greek_unicode_to_latex(c: char) -> Option<&'static str> {
    Some(match c {
        'α' => r"\alpha",
        'β' => r"\beta",
        'γ' => r"\gamma",
        'δ' => r"\delta",
        'ε' => r"\varepsilon",
        'ϵ' => r"\epsilon",
        'ζ' => r"\zeta",
        'η' => r"\eta",
        'θ' => r"\theta",
        'ι' => r"\iota",
        'κ' => r"\kappa",
        'λ' => r"\lambda",
        'μ' => r"\mu",
        'ν' => r"\nu",
        'ξ' => r"\xi",
        'π' => r"\pi",
        'ρ' => r"\rho",
        'σ' => r"\sigma",
        'τ' => r"\tau",
        'υ' => r"\upsilon",
        'φ' => r"\varphi",
        'ϕ' => r"\phi",
        'χ' => r"\chi",
        'ψ' => r"\psi",
        'ω' => r"\omega",
        'Γ' => r"\Gamma",
        'Δ' => r"\Delta",
        'Θ' => r"\Theta",
        'Λ' => r"\Lambda",
        'Ξ' => r"\Xi",
        'Π' => r"\Pi",
        'Σ' => r"\Sigma",
        'Υ' => r"\Upsilon",
        'Φ' => r"\Phi",
        'Ψ' => r"\Psi",
        'Ω' => r"\Omega",
        _ => return None,
    })
}

fn escape_latex_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '_' => out.push_str(r"\_"),
            '%' => out.push_str(r"\%"),
            '#' => out.push_str(r"\#"),
            '$' => out.push_str(r"\$"),
            '&' => out.push_str(r"\&"),
            '{' => out.push_str(r"\{"),
            '}' => out.push_str(r"\}"),
            '\\' => out.push_str(r"\backslash "),
            '~' => out.push_str(r"\sim "),
            '^' => out.push_str(r"\wedge "),
            _ if c.is_alphanumeric() => {
                if let Some(cmd) = greek_unicode_to_latex(c) {
                    out.push_str(cmd);
                    out.push(' ');
                } else {
                    out.push(c);
                }
            }
            _ => out.push_str(r"\_"),
        }
    }
    out
}

fn format_ident_part(part: &str) -> String {
    let mut chars = part.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        if let Some(cmd) = greek_unicode_to_latex(c) {
            return cmd.to_owned();
        }
        if c.is_ascii_alphabetic() {
            return c.to_string();
        }
    }
    format!(r"\mathrm{{{}}}", escape_latex_ident(part))
}

/// Format an identifier safely for LaTeX math mode (handling multi-underscore names
/// such as `q_heat_1` without triggering `Double subscript` errors).
pub fn format_ident_latex(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    match trimmed {
        "pi" | "PI" | "π" => return r"\pi".to_owned(),
        "e" => return "e".to_owned(),
        "tau" | "τ" => return r"\tau".to_owned(),
        _ => {}
    }
    if let Some((head, tail)) = trimmed.split_once('_') {
        if !head.is_empty() && !tail.is_empty() {
            let head_tex = format_ident_part(head);
            return format!(r"{head_tex}_{{\mathrm{{{}}}}}", escape_latex_ident(tail));
        }
    }
    format_ident_part(trimmed)
}

/// LaTeX for a whole expression string, or None when it does not parse.
pub fn to_latex_opt(source: &str) -> Option<String> {
    let ast = parse(source).ok()?;
    let latex = to_latex(&ast);
    if latex.trim().is_empty() {
        None
    } else {
        Some(latex)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    Bang,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
    AndAnd,
    OrOr,
    LParen,
    RParen,
    Comma,
    End,
}

/// Parse an expression into an AST.
pub fn parse(source: &str) -> Result<Expr, String> {
    let tokens = tokenize(source)?;
    let mut parser = Parser { tokens, pos: 0 };
    let expr = parser.parse_expr()?;
    match parser.peek() {
        Tok::End => Ok(expr),
        other => Err(format!("表达式末尾有多余内容: {:?}", other)),
    }
}

/// Validate syntax without needing any variable values.
pub fn check_syntax(source: &str) -> Result<(), String> {
    parse(source).map(|_| ())
}

/// Evaluate an expression using a plain variable map.
pub fn eval(source: &str, vars: &HashMap<String, f64>) -> Result<f64, String> {
    let ast = parse(source)?;
    eval_ast(&ast, &mut |name| {
        builtin_constant(name).or_else(|| vars.get(name).copied())
    })
}

/// Evaluate an already parsed AST with a custom lookup function.
pub fn eval_ast(ast: &Expr, lookup: &mut dyn FnMut(&str) -> Option<f64>) -> Result<f64, String> {
    match ast {
        Expr::Num(v) => Ok(*v),
        Expr::Var(name) => lookup(name).ok_or_else(|| format!("未知变量或参数: {name}")),
        Expr::Neg(inner) => finite(-eval_ast(inner, lookup)?),
        Expr::Not(inner) => {
            let v = eval_ast(inner, lookup)?;
            Ok(if v.is_finite() && v != 0.0 { 0.0 } else { 1.0 })
        }
        Expr::Bin(BinOp::And, a, b) => {
            let av = eval_ast(a, lookup)?;
            if !(av.is_finite() && av != 0.0) {
                return Ok(0.0);
            }
            let bv = eval_ast(b, lookup)?;
            Ok(if bv.is_finite() && bv != 0.0 { 1.0 } else { 0.0 })
        }
        Expr::Bin(BinOp::Or, a, b) => {
            let av = eval_ast(a, lookup)?;
            if av.is_finite() && av != 0.0 {
                return Ok(1.0);
            }
            let bv = eval_ast(b, lookup)?;
            Ok(if bv.is_finite() && bv != 0.0 { 1.0 } else { 0.0 })
        }
        Expr::Bin(op, a, b) => {
            let a = eval_ast(a, lookup)?;
            let b = eval_ast(b, lookup)?;
            match op {
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                    if a.is_nan() || b.is_nan() {
                        return Ok(0.0);
                    }
                    let cond = match op {
                        BinOp::Lt => a < b,
                        BinOp::Le => a <= b,
                        BinOp::Gt => a > b,
                        BinOp::Ge => a >= b,
                        BinOp::Eq => a == b,
                        BinOp::Ne => a != b,
                        _ => unreachable!(),
                    };
                    return Ok(if cond { 1.0 } else { 0.0 });
                }
                _ => {}
            }
            let out = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a * b,
                BinOp::Div => {
                    if b.abs() < 1e-300 {
                        return Err("除数为零".to_owned());
                    }
                    a / b
                }
                BinOp::Rem => {
                    if b.abs() < 1e-300 {
                        return Err("取余的除数为零".to_owned());
                    }
                    a % b
                }
                BinOp::Pow => a.powf(b),
                BinOp::Lt
                | BinOp::Le
                | BinOp::Gt
                | BinOp::Ge
                | BinOp::Eq
                | BinOp::Ne
                | BinOp::And
                | BinOp::Or => unreachable!(),
            };
            finite(out)
        }
        Expr::Call(name, args) => {
            if name.eq_ignore_ascii_case("if") && !has_user_function(name, args.len()) {
                if args.len() != 3 {
                    return Err(format!(
                        "函数 {name} 需要 3 个参数，但提供了 {} 个",
                        args.len()
                    ));
                }
                let cond = eval_ast(&args[0], lookup)?;
                return if cond.is_finite() && cond != 0.0 {
                    eval_ast(&args[1], lookup)
                } else {
                    eval_ast(&args[2], lookup)
                };
            }
            let mut vals = Vec::with_capacity(args.len());
            for arg in args {
                vals.push(eval_ast(arg, lookup)?);
            }
            if let Some(user) = call_user_function(name, &vals) {
                return user;
            }
            call_function(name, &vals)
        }
    }
}

fn finite(v: f64) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err("计算结果不是有限数值（检查定义域或是否除以零）".to_owned())
    }
}

/// Mathematical constants available inside every expression.
pub fn builtin_constant(name: &str) -> Option<f64> {
    match name {
        "pi" | "PI" | "π" => Some(std::f64::consts::PI),
        "e" | "E" => Some(std::f64::consts::E),
        "tau" | "τ" => Some(std::f64::consts::TAU),
        _ => None,
    }
}

fn call_function(name: &str, a: &[f64]) -> Result<f64, String> {
    let lname = name.to_ascii_lowercase();
    let need = |n: usize| -> Result<(), String> {
        if a.len() == n {
            Ok(())
        } else {
            Err(format!("函数 {name} 需要 {n} 个参数，但提供了 {} 个", a.len()))
        }
    };
    let one = |f: fn(f64) -> f64| -> Result<f64, String> {
        need(1)?;
        finite(f(a[0]))
    };
    match lname.as_str() {
        "sin" => one(f64::sin),
        "cos" => one(f64::cos),
        "tan" => one(f64::tan),
        "asin" => one(f64::asin),
        "acos" => one(f64::acos),
        "atan" => one(f64::atan),
        "sinh" => one(f64::sinh),
        "cosh" => one(f64::cosh),
        "tanh" => one(f64::tanh),
        "exp" => one(f64::exp),
        "exp2" => one(f64::exp2),
        "ln" => {
            need(1)?;
            if a[0] <= 0.0 {
                return Err("ln 的参数必须大于 0".to_owned());
            }
            finite(a[0].ln())
        }
        "log" | "log10" => {
            need(1)?;
            if a[0] <= 0.0 {
                return Err("log10 的参数必须大于 0".to_owned());
            }
            finite(a[0].log10())
        }
        "log2" => {
            need(1)?;
            if a[0] <= 0.0 {
                return Err("log2 的参数必须大于 0".to_owned());
            }
            finite(a[0].log2())
        }
        "sqrt" => {
            need(1)?;
            if a[0] < 0.0 {
                return Err("sqrt 的参数不能为负数".to_owned());
            }
            finite(a[0].sqrt())
        }
        "abs" => one(f64::abs),
        "floor" => one(f64::floor),
        "ceil" => one(f64::ceil),
        "round" => one(f64::round),
        "sign" => one(f64::signum),
        "atan2" => {
            need(2)?;
            finite(a[0].atan2(a[1]))
        }
        "pow" => {
            need(2)?;
            finite(a[0].powf(a[1]))
        }
        "hypot" => {
            need(2)?;
            finite(a[0].hypot(a[1]))
        }
        "min" => {
            if a.is_empty() {
                return Err("min 至少需要 1 个参数".to_owned());
            }
            finite(a.iter().copied().fold(f64::INFINITY, f64::min))
        }
        "max" => {
            if a.is_empty() {
                return Err("max 至少需要 1 个参数".to_owned());
            }
            finite(a.iter().copied().fold(f64::NEG_INFINITY, f64::max))
        }
        "clamp" => {
            need(3)?;
            finite(a[0].clamp(a[1].min(a[2]), a[1].max(a[2])))
        }
        "step" => {
            need(1)?;
            Ok(if a[0] >= 0.0 { 1.0 } else { 0.0 })
        }
        "gauss" => {
            // gauss(x, sigma) = exp(-x^2 / (2 sigma^2))
            need(2)?;
            if a[1] == 0.0 {
                return Err("gauss 的 sigma 不能为 0".to_owned());
            }
            finite((-a[0] * a[0] / (2.0 * a[1] * a[1])).exp())
        }
        _ => Err(format!("未知函数: {name}")),
    }
}

/// True if `name` can be used as a parameter identifier.
pub fn is_valid_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_alphabetic() || first == '_') {
        return false;
    }
    if !chars.all(|c| c.is_alphanumeric() || c == '_') {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    !matches!(
        lower.as_str(),
        "pi" | "e" | "tau" | "x" | "y" | "z" | "sin" | "cos" | "tan" | "exp" | "sqrt" | "ln"
            | "log" | "log10" | "abs" | "min" | "max" | "pow" | "atan2" | "gauss" | "step"
    )
}

fn tokenize(source: &str) -> Result<Vec<Tok>, String> {
    let chars: Vec<char> = source.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
        {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                let save = i;
                i += 1;
                if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                    i += 1;
                }
                let exp_start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i == exp_start {
                    i = save;
                }
            }
            let text: String = chars[start..i].iter().collect();
            let value: f64 = text
                .parse()
                .map_err(|_| format!("无效数字: {text}"))?;
            if !value.is_finite() {
                return Err(format!("数字超出范围: {text}"));
            }
            out.push(Tok::Num(value));
            continue;
        }
        if c.is_alphabetic() || c == '_' || c == 'π' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Tok::Ident(chars[start..i].iter().collect()));
            continue;
        }
        let next_c = chars.get(i + 1).copied();
        match (c, next_c) {
            ('<', Some('=')) => {
                out.push(Tok::Le);
                i += 2;
                continue;
            }
            ('>', Some('=')) => {
                out.push(Tok::Ge);
                i += 2;
                continue;
            }
            ('=', Some('=')) => {
                out.push(Tok::EqEq);
                i += 2;
                continue;
            }
            ('!', Some('=')) => {
                out.push(Tok::BangEq);
                i += 2;
                continue;
            }
            ('&', Some('&')) => {
                out.push(Tok::AndAnd);
                i += 2;
                continue;
            }
            ('|', Some('|')) => {
                out.push(Tok::OrOr);
                i += 2;
                continue;
            }
            _ => {}
        }
        let tok = match c {
            '+' => Tok::Plus,
            '-' | '−' => Tok::Minus,
            '*' | '×' | '·' => Tok::Star,
            '/' | '÷' => Tok::Slash,
            '%' => Tok::Percent,
            '^' => Tok::Caret,
            '!' => Tok::Bang,
            '<' => Tok::Lt,
            '>' => Tok::Gt,
            '=' => return Err("请使用 '==' 表示相等比较".to_owned()),
            '&' => return Err("请使用 '&&' 表示逻辑与".to_owned()),
            '|' => return Err("请使用 '||' 表示逻辑或".to_owned()),
            '(' | '（' => Tok::LParen,
            ')' | '）' => Tok::RParen,
            ',' | '，' => Tok::Comma,
            _ => return Err(format!("无法识别的字符: '{c}'")),
        };
        out.push(tok);
        i += 1;
    }
    out.push(Tok::End);
    Ok(out)
}

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn bump(&mut self) -> Tok {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Tok::OrOr) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::Bin(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_equality()?;
        while matches!(self.peek(), Tok::AndAnd) {
            self.bump();
            let rhs = self.parse_equality()?;
            lhs = Expr::Bin(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_equality(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_comparison()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::BangEq => BinOp::Ne,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_comparison()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_additive()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_additive()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Tok::Plus => {
                    self.bump();
                    let rhs = self.parse_term()?;
                    lhs = Expr::Bin(BinOp::Add, Box::new(lhs), Box::new(rhs));
                }
                Tok::Minus => {
                    self.bump();
                    let rhs = self.parse_term()?;
                    lhs = Expr::Bin(BinOp::Sub, Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Rem,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        match self.peek() {
            Tok::Minus => {
                self.bump();
                Ok(Expr::Neg(Box::new(self.parse_unary()?)))
            }
            Tok::Plus => {
                self.bump();
                self.parse_unary()
            }
            Tok::Bang => {
                self.bump();
                Ok(Expr::Not(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Tok::Caret) {
            self.bump();
            // Right associative; allows a^-2 because unary is parsed on the rhs.
            let exp = self.parse_unary()?;
            Ok(Expr::Bin(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::Ident(name) => {
                if matches!(self.peek(), Tok::LParen) {
                    self.bump();
                    let mut args = Vec::new();
                    if matches!(self.peek(), Tok::RParen) {
                        self.bump();
                        return Ok(Expr::Call(name, args));
                    }
                    loop {
                        args.push(self.parse_expr()?);
                        match self.peek() {
                            Tok::Comma => {
                                self.bump();
                            }
                            Tok::RParen => {
                                self.bump();
                                break;
                            }
                            _ => return Err(format!("函数 {name} 的参数列表缺少逗号或右括号")),
                        }
                    }
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Tok::LParen => {
                let inner = self.parse_expr()?;
                match self.bump() {
                    Tok::RParen => Ok(inner),
                    _ => Err("缺少右括号 ')'".to_owned()),
                }
            }
            Tok::Minus => Ok(Expr::Neg(Box::new(self.parse_unary()?))),
            Tok::Plus => self.parse_unary(),
            Tok::End => Err("表达式不完整".to_owned()),
            other => Err(format!("此处不应出现 {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_and_precedence() {
        let vars = HashMap::new();
        assert_eq!(eval("1 + 2 * 3", &vars).unwrap(), 7.0);
        assert_eq!(eval("(1 + 2) * 3", &vars).unwrap(), 9.0);
        assert_eq!(eval("2^3^2", &vars).unwrap(), 512.0);
        assert_eq!(eval("-2^2", &vars).unwrap(), -4.0);
        assert_eq!(eval("2^-2", &vars).unwrap(), 0.25);
        assert_eq!(eval("1e-3 * 2", &vars).unwrap(), 0.002);
    }

    #[test]
    fn variables_and_functions() {
        let mut vars = HashMap::new();
        vars.insert("L".to_owned(), 0.12);
        vars.insert("H".to_owned(), 0.02);
        assert!((eval("L/2", &vars).unwrap() - 0.06).abs() < 1e-12);
        assert!((eval("sqrt(L^2 + H^2)", &vars).unwrap() - (0.12f64 * 0.12 + 0.02 * 0.02).sqrt()).abs() < 1e-12);
        assert!((eval("max(3, L, 5)", &vars).unwrap() - 5.0).abs() < 1e-12);
        assert!((eval("exp(0)", &vars).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn errors_are_reported() {
        let vars = HashMap::new();
        assert!(eval("1 +", &vars).is_err());
        assert!(eval("foo(1)", &vars).is_err());
        assert!(eval("nope + 1", &vars).is_err());
        assert!(eval("1/0", &vars).is_err());
        assert!(eval("sqrt(-1)", &vars).is_err());
        assert!(eval("(1 + 2", &vars).is_err());
    }

    #[test]
    fn latex_conversion() {
        assert_eq!(to_latex_opt("L/2").unwrap(), r"\frac{L}{2}");
        assert_eq!(to_latex_opt("x^2*exp(-x^2)").unwrap(), r"{x}^{2} \cdot \exp(-{x}^{2})");
        assert_eq!(to_latex_opt("sqrt(2)").unwrap(), r"\sqrt{2}");
        assert_eq!(to_latex_opt("T_amb + 50").unwrap(), r"T_{\mathrm{amb}} + 50");
        assert_eq!(to_latex_opt("pi").unwrap(), r"\pi");
        // Precedence & associativity parentheses
        assert_eq!(to_latex_opt("(a + b) * c").unwrap(), r"(a + b) \cdot c");
        assert_eq!(to_latex_opt("(a + b)^2").unwrap(), r"{(a + b)}^{2}");
        assert_eq!(to_latex_opt("-(a + b)").unwrap(), r"-(a + b)");
        assert_eq!(to_latex_opt("a - (b - c)").unwrap(), r"a - (b - c)");
        assert_eq!(to_latex_opt("(-x)^2").unwrap(), r"{(-x)}^{2}");
        assert_eq!(to_latex_opt("(a^b)^c").unwrap(), r"{({a}^{b})}^{c}");
        // Modulo, functions, abs, min/max, multi-underscore identifiers
        assert_eq!(to_latex_opt("a % b").unwrap(), r"a\,\mathrm{mod}\,b");
        assert_eq!(to_latex_opt("sin(x + y)").unwrap(), r"\sin(x + y)");
        assert_eq!(to_latex_opt("abs(x - y)").unwrap(), r"\left|x - y\right|");
        assert_eq!(to_latex_opt("min(a, b)").unwrap(), r"\min(a, b)");
        assert_eq!(to_latex_opt("max(a, b)").unwrap(), r"\max(a, b)");
        assert_eq!(to_latex_opt("q_heat_1 + 1").unwrap(), r"q_{\mathrm{heat\_1}} + 1");
        assert_eq!(to_latex_opt("2 * (5 % 3)").unwrap(), r"2 \cdot (5\,\mathrm{mod}\,3)");
        assert_eq!(to_latex_opt("π").unwrap(), r"\pi");
        assert_eq!(to_latex_opt("τ").unwrap(), r"\tau");
        assert_eq!(builtin_constant("τ"), builtin_constant("tau"));
        assert_eq!(to_latex_opt("α_ref + β_ref").unwrap(), r"\alpha_{\mathrm{ref}} + \beta_{\mathrm{ref}}");
        assert_ne!(format_ident_latex("ε"), format_ident_latex("ϵ"));
        assert_ne!(format_ident_latex("φ"), format_ident_latex("ϕ"));
        assert_ne!(format_ident_latex("α_ref"), format_ident_latex("β_ref"));
        assert_eq!(format_ident_latex(""), "");
        assert_eq!(format_ident_latex("   "), "");
        assert_eq!(to_latex_opt("1 +"), None);
        assert_eq!(to_latex_opt(""), None);
        // Every rendered expression must stay valid for the LaTeX engine.
        for src in [
            "L/2",
            "x^2*exp(-x^2)",
            "sqrt(2)",
            "T_amb + 50",
            "pi",
            "min(1, 2)",
            "max(a, b)",
            "(a + b) * c",
            "(a + b)^2",
            "-(a + b)",
            "a - (b - c)",
            "a % b",
            "sin(x + y)",
            "abs(x - y)",
            "q_heat_1 + 1",
            "_lead + trail_",
            "2 * (5 % 3)",
            "π * α_ref + β_ref",
            "ε + ϵ + φ + ϕ + τ",
        ] {
            let latex = to_latex_opt(src).unwrap();
            let font = crate::math_render::test_font();
            let (shapes, _) = latex_rust::latex_to_shapes(
                &format!(r"\color[HTML]{{000000}}{{{latex}}}"),
                font,
                &latex_rust::EguiOptions::new(),
                eframe::egui::Pos2::ZERO,
                14.0,
            )
            .unwrap_or_else(|e| panic!("LaTeX `{latex}` (from {src}) failed: {e}"));
            assert!(!shapes.is_empty(), "LaTeX `{latex}` produced no shapes");
        }
    }

    #[test]
    fn user_function_shadows_builtin_latex_notation() {
        clear_user_functions();
        assert_eq!(to_latex_opt("asin(0.5)").unwrap(), r"\arcsin(0.5)");
        set_user_functions(&[("asin".to_owned(), vec!["t".to_owned()], "2 * t".to_owned())]);
        assert_eq!(to_latex_opt("asin(0.5)").unwrap(), r"\mathrm{asin}(0.5)");
        // Different arity for the same function name still uses built-in notation.
        set_user_functions(&[(
            "asin".to_owned(),
            vec!["x".to_owned(), "y".to_owned()],
            "x + y".to_owned(),
        )]);
        assert_eq!(to_latex_opt("asin(0.5)").unwrap(), r"\arcsin(0.5)");
        assert_eq!(to_latex_opt("asin(1, 2)").unwrap(), r"\mathrm{asin}(1, 2)");
        clear_user_functions();
    }

    #[test]
    fn relational_and_logical_operators_precedence_short_circuit_and_nan() {
        let mut vars = HashMap::new();
        vars.insert("T".into(), 360.0);
        vars.insert("x".into(), 0.0);
        vars.insert("nan_v".into(), f64::NAN);

        // Precedence: arithmetic > comparison > equality > && > ||
        assert_eq!(eval("T - 10 >= 350 && x == 0", &vars).unwrap(), 1.0);
        assert_eq!(eval("T < 300 || T > 350 && x == 0", &vars).unwrap(), 1.0);
        assert_eq!(eval("!(T < 300) && (T != 300)", &vars).unwrap(), 1.0);
        assert_eq!(eval("!1", &vars).unwrap(), 0.0);
        assert_eq!(eval("!0", &vars).unwrap(), 1.0);
        assert_eq!(eval("2 + 3 * (T > 350)", &vars).unwrap(), 5.0);

        // Short-circuit prevents division by zero on rhs.
        assert_eq!(eval("x != 0 && 1 / x > 2", &vars).unwrap(), 0.0);
        assert_eq!(eval("x == 0 || 1 / x > 2", &vars).unwrap(), 1.0);

        // NaN comparisons always evaluate to false (0.0), never leaking true.
        assert_eq!(eval("nan_v > 0", &vars).unwrap(), 0.0);
        assert_eq!(eval("nan_v < 0", &vars).unwrap(), 0.0);
        assert_eq!(eval("nan_v == nan_v", &vars).unwrap(), 0.0);
        assert_eq!(eval("nan_v != 0", &vars).unwrap(), 0.0);
        assert_eq!(eval("nan_v != nan_v", &vars).unwrap(), 0.0);

        // Single =, &, | fail closed.
        assert!(parse("T = 300").is_err());
        assert!(parse("T > 300 & x > 0").is_err());
        assert!(parse("T > 300 | x > 0").is_err());

        // collect_vars extracts only variable identifiers.
        let ast = parse("sin(T) + (vm > sigma_y && x >= 0)").unwrap();
        let mut used = std::collections::HashSet::new();
        collect_vars(&ast, &mut used);
        assert!(used.contains("T") && used.contains("vm") && used.contains("sigma_y") && used.contains("x"));
        assert!(!used.contains("sin"));

        // LaTeX formatting succeeds for relational/logical expressions.
        let latex = to_latex_opt("T > 350 && !(x == 0)").unwrap();
        assert!(latex.contains(r"\land") && latex.contains(r"
eg"));
    }
}
