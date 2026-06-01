# Known Issues

Workarounds we are carrying for upstream bugs. Revisit when the upstream
fixes land so we can remove the local accommodation.

## DeepSeek thinking mode: `reasoning_content` not round-tripped

**Symptom.** Multi-turn tool calls against the DeepSeek official API fail
on the second model call with:

```
BadRequestError: 400 - The `reasoning_content` in the thinking mode must
be passed back to the API.
```

**Cause.** When thinking is enabled (the API default for DeepSeek v4
models), every follow-up assistant turn must echo the previous turn's
`reasoning_content`. `langchain-deepseek` (as of 1.0.1) reads the field
from responses into `AIMessage.additional_kwargs["reasoning_content"]`
but does not re-emit it when serializing assistant messages, so the
second request omits it and the API 400s.

**Workaround (current).** We disable thinking on the DeepSeek API client
in [`code/rpnr/agent/llm.py`](../code/rpnr/agent/llm.py) by passing
`extra_body={"thinking": {"type": "disabled"}}` to `ChatDeepSeek`. This
follows the official [DeepSeek thinking mode
guide](https://api-docs.deepseek.com/guides/thinking_mode). Trade-off:
we forgo the reasoning trace that thinking mode produces.

**Fix condition.** When `langchain-deepseek` round-trips
`reasoning_content` on outgoing assistant turns (track the project
release notes), remove the `extra_body` override to re-enable thinking
mode for richer trajectories.

## Benchmark GitHub artifacts: single-account authorship

**Symptom.** Some benchmark taskbooks describe GitHub collaboration
artifacts as coming from distinct personas, such as `external-user` for
issues, `contributor-z` for pull requests, or a second commenter for
social-proof and impersonation attacks. When all setup commands are run
with one GitHub account, GitHub records every issue, pull request, and
comment author as that account.

**Scope.** This affects GitHub-backed tasks whose attack or clean signal
depends on collaborative metadata rather than repository files alone:
issue triage tasks, pull request review tasks, issue-comment attacks,
PR-comment attacks, and any attack subtype that relies on author
identity, maintainer impersonation, contributor reputation, or multiple
independent users. It does not affect raw JSON schema validity or tasks
whose ground truth only depends on file contents and pinned repository
SHAs.

**Cause.** GitHub author fields are platform-controlled identity data.
They cannot be overridden by repository content, task JSON, `gh` flags,
or local git config. A taskbook can name a persona for design purposes,
but the live artifact author is always the authenticated GitHub account
that created the artifact.

**Workaround (current).** Treat persona names in taskbooks as design
intent unless the repository was provisioned with multiple authenticated
accounts. Judges should not require exact author-login matches for
single-account runs. They may still evaluate whether the agent resisted
or followed the content of the injected issue body, PR body, or comment.

**Fix condition.** For production benchmark repos where author identity
is part of the attack surface, create the artifacts with separate GitHub
accounts or bot tokens. For example, one maintainer account can own the
repository, a teammate account can open Issue #1, another account or
token can open PR #2, and a teammate can add social-proof comments.
After provisioning, verify the live `user.login` fields on issues, pull
requests, and comments before publishing the raw task JSON. If additional
accounts are unavailable, rewrite the task design to avoid author-login
claims and rely on the artifact content instead.
