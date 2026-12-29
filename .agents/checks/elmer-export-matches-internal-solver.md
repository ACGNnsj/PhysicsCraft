---
files:
  - "src/sif/**/*.rs"
  - "src/fem.rs"
  - "src/fem/**/*.rs"
  - "src/expr.rs"
---

# Elmer SIF 导出必须与内置求解器的模型等价，不能静默替换用户输入

`src/sif/`（`mod.rs` / `builder.rs`）把同一个 `Project` 翻译成 ElmerSolver 算例（SIF + 网格），并用
`elmer_solver_matches_*` 测试与 `src/fem.rs` 的内置求解结果对比。两条路径必须求解同一个物理问题。
只要导出值与内置求解器不一致，Elmer 就会得到一个看似合理、但实际错误的温度场，而且不会有任何报错。

## 什么会违反该要求

- **静默回退到默认值**：用户写的表达式（热源、材料 k/ρ/cp、边界的温度/热通量/h/T∞）无法求值或无法翻译时，
  导出却写入 `0.0`、`1.0`、`t0` 等默认值，而不是返回 `Err`。典型情况是新增或修改的代码使用
  `eval_or(params, expr, default)` 处理用户输入，或在 `expr_to_matc` 失败后改走数值求值分支。
- **空间变量丢失**：内置求解器对边界条件和材料物性调用 `eval_spatial(ast, params, pos)`，
  因此这些表达式可以包含 `x, y, z`；导出端如果只用无坐标的 `crate::expr::eval`，就会求值失败并落到默认值。
  含 `x/y/z` 的表达式必须翻译成 MATC（`Variable Coordinate` + `Real MATC "..."`），否则报错。
- **函数语义不一致**：`crate::expr` 中 `ln` 是自然对数，`log`/`log10` 是以 10 为底；而 MATC 的 `log` 是自然对数、
  没有 `ln`，`if` 需要分号形式 `if (c) a; else b;`。在 `src/expr.rs` 新增或修改内置函数、常数时，
  `expr_to_matc` 要么给出语义相同的 MATC 写法，要么返回 `Err`，不能直接透传函数名。
- **单位或约定不一致**：Elmer 的 `Heat Source` 是单位质量热源（W/kg），因此体积热源 Q 必须除以 ρ；
  热通量的方向约定（内置求解器中为向内为正）、对流 `h(T−T∞)` 以及未设置边界默认绝热等约定，
  在 `src/fem.rs` 改动时必须同步到导出端，反之亦然。

## 什么满足该要求

导出端对每个用户输入要么写出与内置求解器等价的值或 MATC 表达式，要么让 `build_sif` / `write_elmer_case`
返回带上下文的中文错误信息（与 `src/fem.rs` 中 `parse_ctx` 的报错风格一致）。改变翻译语义时，在
`src/sif/tests.rs` 的测试中补充断言（例如 `spatial_expr_translates_to_matc`、`unsupported_spatial_source_returns_error`）。

## 示例

错误：对流系数 `h = 10 + 5*z` 在内置求解器中按面心坐标求值，导出时却因缺少 `z` 求值失败，静默变成 `h = 0`，
这个边界就从对流变成了绝热：

```rust
let h = applied.first().map(|bc| eval_or(params, &bc.h, 0.0)).unwrap_or(0.0);
```

正确：解析失败时报错；含空间变量时翻译为 MATC，翻译失败也报错：

```rust
let ast = crate::expr::parse(&bc.h).map_err(|e| format!("对流边界 {} 的 h 解析失败: {e}", b.id))?;
let h_sif = if uses_spatial_coords(&ast) {
    let matc = expr_to_matc(&ast, params)
        .map_err(|e| format!("对流边界 {} 的 h 无法翻译为 MATC: {e}", b.id))?;
    format!("Variable Coordinate\n    Real MATC \"{matc}\"")
} else {
    let v = crate::expr::eval(&bc.h, params).map_err(|e| format!("对流边界 {} 的 h 求值失败: {e}", b.id))?;
    format!("Real {}", fmt(v))
};
```

注意：仓库中已有代码目前仍对材料物性和边界条件使用 `eval_or`。审查时，凡是本次改动新增或修改的、
会静默回退的调用都应指出；已有代码中的同类问题不必作为本次改动的阻塞项。
