use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tools::{is_edit, is_read_only};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum PermissionMode {
    /// Ask before edits and shell commands.
    #[default]
    Ask,
    /// Apply file edits automatically, ask before shell commands.
    AcceptEdits,
    /// Read-only: only reading/searching tools may run.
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
        PermissionMode::Plan => Decision::Deny(
            "Plan mode is read-only: describe the changes you would make instead of making them."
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
            if !compound && always.contains(&rule_key(tool, args)) {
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
        assert_eq!(
            decide(PermissionMode::Bypass, "Bash", &bash, &none),
            Decision::Allow
        );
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
