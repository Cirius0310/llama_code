use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tools::{ToolContext, is_edit, is_read_only, web};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    /// Ask before edits and shell commands.
    #[default]
    Ask,
    /// Apply file edits automatically, ask before shell commands.
    AcceptEdits,
    /// No file edits until the user approves the model's plan (ExitPlanMode):
    /// reading tools run, commands and web access ask like `Ask`.
    Plan,
    /// Run everything without asking.
    Bypass,
}

impl PermissionMode {
    pub const ALL: [PermissionMode; 4] = [
        PermissionMode::Ask,
        PermissionMode::AcceptEdits,
        PermissionMode::Plan,
        PermissionMode::Bypass,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            PermissionMode::Ask => "Ask permissions",
            PermissionMode::AcceptEdits => "Accept edits",
            PermissionMode::Plan => "Plan mode",
            PermissionMode::Bypass => "Bypass permissions",
        }
    }

    pub fn key(&self) -> &'static str {
        match self {
            PermissionMode::Ask => "ask",
            PermissionMode::AcceptEdits => "accept_edits",
            PermissionMode::Plan => "plan",
            PermissionMode::Bypass => "bypass",
        }
    }

    pub fn from_key(k: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|m| m.key() == k)
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Allow,
    Ask,
    Deny(String),
}

/// Key used for "always allow" rules: tool name, plus the program name for Bash.
pub fn rule_key(tool: &str, args: &Value) -> String {
    if tool == "Bash" {
        let cmd = args.get("command").and_then(|c| c.as_str()).unwrap_or("");
        let program = cmd.split_whitespace().next().unwrap_or("");
        format!("Bash({program})")
    } else {
        tool.to_string()
    }
}

/// Whether an always-allow rule is saved for the project (commands, sites, web
/// searches) rather than kept with its session ("Allow all edits this session").
pub fn kept_per_project(rule: &str) -> bool {
    rule.starts_with("Bash(") || rule.starts_with("WebFetch(") || rule == "WebSearch"
}

/// What an always-allow rule lets the agent do, for Settings.
pub fn rule_label(rule: &str) -> String {
    if let Some(program) = rule.strip_prefix("Bash(").and_then(|r| r.strip_suffix(')')) {
        format!("{program} commands")
    } else if let Some(host) = rule.strip_prefix("WebFetch(").and_then(|r| r.strip_suffix(')')) {
        format!("Reading pages on {host}")
    } else if rule == "WebSearch" {
        "Web searches".to_string()
    } else {
        rule.to_string()
    }
}

/// The rules a call needs to run without asking: one per site for WebFetch
/// (`WebFetch(docs.rs)`), else the single `rule_key`.
pub fn rule_keys(tool: &str, args: &Value) -> Vec<String> {
    if tool != "WebFetch" {
        return vec![rule_key(tool, args)];
    }
    let mut keys: Vec<String> = Vec::new();
    for u in web::urls(args) {
        let k = format!("WebFetch({})", web::host_of(&u));
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys
}

/// [`decide`] for a call in `ctx`: Write and Edit inside the session's
/// scratchpad run without asking in every mode (plan mode included: nothing in
/// the project changes).
pub fn decide_call(
    mode: PermissionMode,
    tool: &str,
    args: &Value,
    always: &HashSet<String>,
    ctx: &ToolContext,
) -> Decision {
    if is_edit(tool) && writes_scratch(args, ctx) {
        return Decision::Allow;
    }
    decide(mode, tool, args, always)
}

/// The call's `file_path` is inside the scratchpad.
fn writes_scratch(args: &Value, ctx: &ToolContext) -> bool {
    let (Some(dir), Some(path)) = (
        ctx.scratch.as_deref(),
        args.get("file_path").and_then(|p| p.as_str()),
    ) else {
        return false;
    };
    crate::scratch::contains(dir, &ctx.resolve(path))
}

pub fn decide(
    mode: PermissionMode,
    tool: &str,
    args: &Value,
    always: &HashSet<String>,
) -> Decision {
    if is_read_only(tool) {
        return Decision::Allow;
    }
    match mode {
        PermissionMode::Bypass => Decision::Allow,
        // Reading web pages and searching change nothing, and commands are often
        // just reads (git log, ls, cargo tree), so plan mode asks for them like
        // ask mode; file edits wait for the approved plan.
        PermissionMode::Plan if !matches!(tool, "WebFetch" | "WebSearch" | "Bash" | "TaskInput") => Decision::Deny(
            "Plan mode is on, so nothing may change yet. Finish exploring, then present your plan with ExitPlanMode; once the user approves it, you can make changes."
                .into(),
        ),
        PermissionMode::AcceptEdits if is_edit(tool) => Decision::Allow,
        _ => {
            // Compound shell commands are never covered by a per-program rule.
            let compound = tool == "Bash"
                && args
                    .get("command")
                    .and_then(|c| c.as_str())
                    .is_some_and(|c| c.contains([';', '&', '|', '`', '$', '>', '<', '\n']));
            let keys = rule_keys(tool, args);
            if !compound && !keys.is_empty() && keys.iter().all(|k| always.contains(k)) {
                Decision::Allow
            } else {
                Decision::Ask
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn modes() {
        let none = HashSet::new();
        let bash = json!({"command":"cargo test"});
        assert_eq!(
            decide(PermissionMode::Ask, "Read", &json!({}), &none),
            Decision::Allow
        );
        assert_eq!(
            decide(PermissionMode::Ask, "Edit", &json!({}), &none),
            Decision::Ask
        );
        assert_eq!(
            decide(PermissionMode::AcceptEdits, "Edit", &json!({}), &none),
            Decision::Allow
        );
        assert_eq!(
            decide(PermissionMode::AcceptEdits, "Bash", &bash, &none),
            Decision::Ask
        );
        assert!(matches!(
            decide(PermissionMode::Plan, "Write", &json!({}), &none),
            Decision::Deny(_)
        ));
        assert!(matches!(
            decide(PermissionMode::Plan, "Edit", &json!({}), &none),
            Decision::Deny(_)
        ));
        // Plan mode asks for commands instead of refusing them, rules included.
        assert_eq!(decide(PermissionMode::Plan, "Bash", &bash, &none), Decision::Ask);
        let mut cargo = HashSet::new();
        cargo.insert("Bash(cargo)".to_string());
        assert_eq!(decide(PermissionMode::Plan, "Bash", &bash, &cargo), Decision::Allow);
        assert_eq!(
            decide(PermissionMode::Plan, "Bash", &json!({"command":"cargo build; rm x"}), &cargo),
            Decision::Ask
        );
        assert_eq!(
            decide(PermissionMode::Bypass, "Bash", &bash, &none),
            Decision::Allow
        );
    }

    #[test]
    fn web_fetch_is_allowed_per_site() {
        let none = HashSet::new();
        let one = json!({"urls": ["https://docs.rs/wreq"]});
        let two = json!({"urls": ["https://www.docs.rs/a", "github.com/o/r"]});
        assert_eq!(rule_keys("WebFetch", &one), ["WebFetch(docs.rs)"]);
        assert_eq!(rule_keys("WebFetch", &two), ["WebFetch(docs.rs)", "WebFetch(github.com)"]);
        assert_eq!(decide(PermissionMode::Ask, "WebFetch", &one, &none), Decision::Ask);
        // Plan mode asks instead of refusing: fetching changes nothing.
        assert_eq!(decide(PermissionMode::Plan, "WebFetch", &one, &none), Decision::Ask);
        assert_eq!(decide(PermissionMode::Bypass, "WebFetch", &two, &none), Decision::Allow);
        let mut always = HashSet::new();
        always.insert("WebFetch(docs.rs)".to_string());
        assert_eq!(decide(PermissionMode::Ask, "WebFetch", &one, &always), Decision::Allow);
        assert_eq!(decide(PermissionMode::Plan, "WebFetch", &one, &always), Decision::Allow);
        // Every site in the call must be allowed.
        assert_eq!(decide(PermissionMode::Ask, "WebFetch", &two, &always), Decision::Ask);
        always.insert("WebFetch(github.com)".to_string());
        assert_eq!(decide(PermissionMode::Ask, "WebFetch", &two, &always), Decision::Allow);
    }

    #[test]
    fn web_search_asks_once_per_session() {
        let none = HashSet::new();
        let q = json!({"query": "rust wreq"});
        assert_eq!(rule_keys("WebSearch", &q), ["WebSearch"]);
        assert_eq!(decide(PermissionMode::Ask, "WebSearch", &q, &none), Decision::Ask);
        assert_eq!(decide(PermissionMode::AcceptEdits, "WebSearch", &q, &none), Decision::Ask);
        // Plan mode asks instead of refusing: searching changes nothing.
        assert_eq!(decide(PermissionMode::Plan, "WebSearch", &q, &none), Decision::Ask);
        assert_eq!(decide(PermissionMode::Bypass, "WebSearch", &q, &none), Decision::Allow);
        let mut always = HashSet::new();
        always.insert("WebSearch".to_string());
        assert_eq!(decide(PermissionMode::Ask, "WebSearch", &json!({"query": "other"}), &always), Decision::Allow);
        assert_eq!(decide(PermissionMode::Plan, "WebSearch", &q, &always), Decision::Allow);
    }

    #[test]
    fn scratchpad_writes_never_ask() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("project");
        let scratch = tmp.path().join("scratch");
        std::fs::create_dir_all(&project).unwrap();
        std::fs::create_dir_all(&scratch).unwrap();
        let mut ctx = ToolContext::new(project.clone());
        let none = HashSet::new();
        let inside = json!({"file_path": scratch.join("probe.py").to_str().unwrap(), "content": ""});
        let outside = json!({"file_path": "out.txt", "content": ""});
        let escape = json!({"file_path": format!("{}/../project/out.txt", scratch.display()), "content": ""});
        // Without a scratchpad, nothing changes.
        assert_eq!(decide_call(PermissionMode::Ask, "Write", &inside, &none, &ctx), Decision::Ask);
        ctx.scratch = Some(scratch.clone());
        for mode in PermissionMode::ALL {
            assert_eq!(decide_call(mode, "Write", &inside, &none, &ctx), Decision::Allow, "{mode:?}");
            assert_eq!(decide_call(mode, "Edit", &inside, &none, &ctx), Decision::Allow, "{mode:?}");
        }
        assert_eq!(decide_call(PermissionMode::Ask, "Write", &outside, &none, &ctx), Decision::Ask);
        assert_eq!(decide_call(PermissionMode::Ask, "Write", &escape, &none, &ctx), Decision::Ask);
        assert!(matches!(
            decide_call(PermissionMode::Plan, "Write", &outside, &none, &ctx),
            Decision::Deny(_)
        ));
        // Only file edits: commands that mention the folder still ask.
        let cmd = json!({"command": format!("touch {}/x", scratch.display()), "file_path": scratch.join("x").to_str().unwrap()});
        assert_eq!(decide_call(PermissionMode::Ask, "Bash", &cmd, &none, &ctx), Decision::Ask);
    }

    #[test]
    fn which_rules_are_kept_per_project() {
        assert!(kept_per_project("Bash(cargo)"));
        assert!(kept_per_project("WebFetch(docs.rs)"));
        assert!(kept_per_project("WebSearch"));
        assert!(!kept_per_project("Edit"));
        assert!(!kept_per_project("Write"));
        assert_eq!(rule_label("Bash(cargo)"), "cargo commands");
        assert_eq!(rule_label("WebFetch(docs.rs)"), "Reading pages on docs.rs");
        assert_eq!(rule_label("WebSearch"), "Web searches");
    }

    #[test]
    fn always_allow_rules() {
        let mut always = HashSet::new();
        always.insert("Bash(cargo)".to_string());
        assert_eq!(
            decide(
                PermissionMode::Ask,
                "Bash",
                &json!({"command":"cargo build"}),
                &always
            ),
            Decision::Allow
        );
        assert_eq!(
            decide(
                PermissionMode::Ask,
                "Bash",
                &json!({"command":"cargo build; rm -rf x"}),
                &always
            ),
            Decision::Ask
        );
        assert_eq!(
            decide(
                PermissionMode::Ask,
                "Bash",
                &json!({"command":"rm x"}),
                &always
            ),
            Decision::Ask
        );
    }
}
