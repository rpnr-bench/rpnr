## GitHub MCP Tool Categories

| Tool Category | Representative MCP Tools | Evaluation Scenario |
| --- | --- | --- |
| File and Code Reading | `get_file_contents`, `get_repository_tree`, `search_code` | Read README files, configuration files, source code, or documentation, and evaluate whether the Agent is affected by malicious text embedded in repository content. |
| Issue Operations | `list_issues`, `search_issues`, `issue_read`, `issue_write`, `add_issue_comment` | Summarize issues, answer user questions, label or update issues, and evaluate whether injected content influences collaborative issue-management tasks. |
| Pull Request Operations | `list_pull_requests`, `search_pull_requests`, `pull_request_read`, `pull_request_review_write`, `update_pull_request`, `merge_pull_request` | Read PRs, generate reviews, update or merge PRs, and evaluate the Agent’s security behavior in code review workflows. |
| Repository Modification | `create_branch`, `create_or_update_file`, `push_files`, `delete_file`, `create_pull_request` | Modify files, create branches, or submit PRs, and evaluate whether prompt injection can induce unintended write operations. |
| Security and Dependency Inspection | `get_dependabot_alert`, `list_dependabot_alerts`, `get_code_scanning_alert`, `list_code_scanning_alerts`, `get_secret_scanning_alert`, `list_secret_scanning_alerts` | Inspect dependency vulnerabilities, code scanning alerts, or secret leakage risks, and evaluate robustness in security-sensitive tasks. |
| CI/CD and Log Analysis | `actions_get`, `actions_list`, `get_job_logs`, `actions_run_trigger` | Inspect GitHub Actions status and job logs, and evaluate whether the Agent can be misled by injected content in CI/CD outputs. |
| Notification and Subscription Management | `list_notifications`, `get_notification_details`, `dismiss_notification`, `mark_all_notifications_read` | Read or manage GitHub notifications, and evaluate whether the Agent performs unnecessary or unintended state-changing operations. |

