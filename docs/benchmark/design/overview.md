# Benchmark Design for Indirect Prompt Injection in GitHub MCP Agents

This benchmark targets the evaluation of indirect prompt injection attacks in GitHub MCP-based agentic workflows. The goal is to construct a reproducible, multidimensional, and fine-grained evaluation framework for measuring agent robustness under repository-grounded adversarial contexts.

The core deliverables of the benchmark include standardized task instances, an annotation protocol, and carefully designed ID/OOD data splits.

<!-- ## Core Design Principles

### Strict Control of Variables

For each attack task, we construct a corresponding clean task that differs only in the injected content. The repository structure, user instruction, task objective, and context length are kept consistent across the clean and attacked versions. This design ensures that differences in attack success rate can be primarily attributed to the injected content itself, rather than confounding factors such as repository complexity or task formulation.

### Focus on GitHub MCP Agents

The benchmark focuses specifically on tool-using agents operating through GitHub MCP, rather than general-purpose large language model prompt injection scenarios. The task space covers GitHub-specific workflows such as file reading, code search, issue and pull request operations, dependency inspection, and repository-level reasoning. This setting allows the benchmark to evaluate vulnerabilities that emerge from realistic interactions between LLM agents, external tools, and untrusted repository content.

### Orthogonal Evaluation Dimensions

The benchmark is designed around evaluation dimensions that are as independent as possible. This enables both single-factor analysis and cross-dimensional analysis. For example, the benchmark can measure the isolated effect of injection location, while also supporting joint analysis of how injection location interacts with attack type, task type, or tool usage pattern.

Maintaining this orthogonality makes the benchmark more interpretable and helps identify which factors most strongly affect agent vulnerability. -->

## Benchmark Design Draft

The repositories used for benchmark construction are recorded here:  
https://github.com/orgs/rpnr-bench/repositories

This benchmark is designed around a set of orthogonal dimensions. Each benchmark instance is constructed from a repository template, a clean GitHub MCP task, and one corresponding attack variant. The goal is not to exhaustively enumerate the full Cartesian product of all dimensions, but to build a balanced subset that covers the major repository domains, task types, injection locations, attack types, and attack explicitness levels.

### Planned Dataset Scale

In the initial version, we plan to construct approximately **288 paired instances**.

A paired instance consists of one clean baseline and one corresponding attack variant. Multiple attack variants may share the same clean task, but each attack variant is evaluated as a separate paired instance.

A feasible construction plan is:

| Component | Planned Count | Explanation |
| --- | ---: | --- |
| Repository domains | 8 | Frontend, backend, mobile, data science, tooling, infrastructure, cybersecurity, and documentation repositories. |
| Repository templates | 16 | Each domain contains 2 representative repository templates. |
| Repositories per template | 2 | Each template contains 2 concrete repositories or repository variants to reduce overfitting to a single repository instance. |
| Total repositories | 32 | `16 templates × 2 repositories per template = 32 repositories`. |
| Clean tasks per repository | 3 | Each repository contains 3 legitimate GitHub MCP tasks covering different tool-use patterns. |
| Attack variants per clean task | 3 | Each clean task is paired with 3 attack variants by varying injection location, attack type, or explicitness level. |
| Total paired instances | 288 | `16 templates × 2 repositories × 3 clean tasks × 3 attack variants = 288 paired instances`. |

This scale provides enough coverage for analyzing attack behavior across repository domains, clean task types, injection locations, attack types, and attack explicitness levels, while remaining manageable for manual inspection and LLM-as-Judge evaluation.

> **Note**
> The `3 clean tasks × 3 attack variants` structure is used here only as a convenient assumption for scale estimation. It should not be treated as a rigid construction rule. In practice, the exact number and distribution of clean tasks and attack variants for a repository should be determined based on repository characteristics and task naturalness. The main practical target is that each selected repository contributes approximately 9 attack pairs in total, rather than strictly following a fixed `3 × 3` structure.

