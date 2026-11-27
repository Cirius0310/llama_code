//! AskUserQuestion: the model asks the user one to four multiple-choice
//! questions. The agent loop shows them in the app and waits for the answers
//! (`agent::run`); this module reads the call and words the reply for the model.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Display, ToolOutput};

pub const NAME: &str = "AskUserQuestion";

const MAX_QUESTIONS: usize = 4;
const MIN_OPTIONS: usize = 2;
const MAX_OPTIONS: usize = 4;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub label: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    pub question: String,
    /// Short label for the question's tab (may be empty).
    #[serde(default)]
    pub header: String,
    pub options: Vec<Choice>,
    #[serde(default)]
    pub multi_select: bool,
}

/// A question and what the user answered, kept for the transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    pub question: String,
    pub answer: String,
}

/// What the user did with the questions.
#[derive(Debug, Clone, PartialEq)]
pub enum QuestionReply {
    /// One answer per question: the chosen labels and any text of their own.
    Answered(Vec<String>),
    /// Closed the questions without answering.
    Dismissed,
}

pub fn definition() -> Value {
    super::tool(
        NAME,
        "Ask the user one to four multiple-choice questions and wait for the answers. Use it when you need the user's decision to go on: unclear requirements, a choice between approaches, preferences. Each question has 2 to 4 options; the user can always type an answer of their own instead, so don't add an \"Other\" option. If you recommend an option, put it first and end its label with \"(Recommended)\". Set multiSelect when more than one option can apply. Ask open-ended questions in your reply instead.",
        json!({"type":"object","properties":{
            "questions":{"type":"array","description":"1 to 4 questions","items":{"type":"object","properties":{
                "question":{"type":"string","description":"The complete question, ending with a question mark"},
                "header":{"type":"string","description":"Very short label shown on the question's tab (at most 12 characters), e.g. \"Database\""},
                "options":{"type":"array","description":"2 to 4 choices","items":{"type":"object","properties":{
                    "label":{"type":"string","description":"The choice as the user sees it (1 to 5 words)"},
                    "description":{"type":"string","description":"What this choice means or what it implies"}
                },"required":["label"]}},
                "multiSelect":{"type":"boolean","description":"Let the user pick more than one option (default false)"}
            },"required":["question","options"]}}
        },"required":["questions"]}),
    )
}

fn text(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

/// Read and check the questions in a call. The error tells the model what to fix.
pub fn parse(args: &Value) -> Result<Vec<Question>, String> {
    let list = match args.get("questions") {
        Some(Value::Array(a)) => a.clone(),
        // A single question object without the list around it.
        Some(q @ Value::Object(_)) => vec![q.clone()],
        // A list sent as a JSON string.
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Array(a)) => a,
            _ => return Err(format!("{NAME}: `questions` must be a list of question objects.")),
        },
        _ => return Err(format!("{NAME}: `questions` is missing.")),
    };
    if list.is_empty() || list.len() > MAX_QUESTIONS {
        return Err(format!(
            "{NAME} takes 1 to {MAX_QUESTIONS} questions; got {}.",
            list.len()
        ));
    }
    let mut out = Vec::new();
    for (i, q) in list.iter().enumerate() {
        let n = i + 1;
        let question = text(q, "question");
        if question.is_empty() {
            return Err(format!("{NAME}: question {n} has no `question` text."));
        }
        let raw = q.get("options").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut options: Vec<Choice> = Vec::new();
        for o in &raw {
            let c = match o {
                // Options given as plain strings.
                Value::String(s) => Choice { label: s.trim().to_string(), description: String::new() },
                o => Choice { label: text(o, "label"), description: text(o, "description") },
            };
            if c.label.is_empty() {
                return Err(format!("{NAME}: an option of question {n} has no `label`."));
            }
            if options.iter().any(|e| e.label.eq_ignore_ascii_case(&c.label)) {
                return Err(format!("{NAME}: question {n} lists the option \"{}\" twice.", c.label));
            }
            options.push(c);
        }
        if options.len() < MIN_OPTIONS || options.len() > MAX_OPTIONS {
            return Err(format!(
                "{NAME}: question {n} needs {MIN_OPTIONS} to {MAX_OPTIONS} options; got {}.",
                options.len()
            ));
        }
        // The app always offers "Other" (an answer of the user's own).
        options.retain(|o| !o.label.trim_end_matches(['.', '…']).eq_ignore_ascii_case("other"));
        let multi_select = ["multiSelect", "multi_select"]
            .iter()
            .find_map(|k| q.get(*k))
            .is_some_and(|v| v.as_bool() == Some(true) || v.as_str() == Some("true"));
        out.push(Question { question, header: text(q, "header"), options, multi_select });
    }
    Ok(out)
}

/// One-line summary of a call (the first question).
pub fn summary(args: &Value) -> String {
    args.get("questions")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .map(|q| text(q, "question"))
        .unwrap_or_default()
}

/// The reply for the model once the user answered.
pub fn answered(questions: &[Question], answers: &[String]) -> ToolOutput {
    let pairs: Vec<Answer> = questions
        .iter()
        .zip(answers)
        .map(|(q, a)| Answer { question: q.question.clone(), answer: a.trim().to_string() })
        .collect();
    let list = pairs
        .iter()
        .map(|p| format!("\"{}\"=\"{}\"", p.question, p.answer))
        .collect::<Vec<_>>()
        .join(", ");
    ToolOutput::ok(format!(
        "The user answered your questions: {list}. Go on with these answers in mind."
    ))
    .with_display(Display::Answers { answers: pairs })
}

/// The reply for the model when the user closed the questions without answering.
pub fn dismissed() -> ToolOutput {
    ToolOutput::err(
        "The user dismissed the questions without answering. Go on with your best judgment, or ask in your reply if you can't.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_questions_and_drops_other() {
        let args = json!({"questions": [
            {"question": "Which  database?", "header": "Database", "options": [
                {"label": "PostgreSQL (Recommended)", "description": "Relational"},
                {"label": "SQLite"},
                {"label": "Other"}
            ]},
            {"question": "Which features?", "options": ["Auth", "Billing"], "multiSelect": true}
        ]});
        let q = parse(&args).unwrap();
        assert_eq!(q.len(), 2);
        assert_eq!(q[0].question, "Which database?");
        assert_eq!(q[0].header, "Database");
        assert_eq!(q[0].options.iter().map(|o| o.label.as_str()).collect::<Vec<_>>(), ["PostgreSQL (Recommended)", "SQLite"]);
        assert_eq!(q[0].options[0].description, "Relational");
        assert!(!q[0].multi_select);
        assert!(q[1].multi_select);
        assert_eq!(q[1].options[1].label, "Billing");
        assert_eq!(summary(&args), "Which database?");
    }

    #[test]
    fn tolerates_a_single_object_or_a_string_list() {
        let one = json!({"questions": {"question": "A or B?", "options": ["A", "B"]}});
        assert_eq!(parse(&one).unwrap().len(), 1);
        let s = json!({"questions": "[{\"question\":\"A or B?\",\"options\":[\"A\",\"B\"]}]"});
        assert_eq!(parse(&s).unwrap()[0].options.len(), 2);
    }

    #[test]
    fn explains_what_is_wrong() {
        assert!(parse(&json!({})).unwrap_err().contains("missing"));
        assert!(parse(&json!({"questions": []})).unwrap_err().contains("1 to 4"));
        let one_option = json!({"questions": [{"question": "Sure?", "options": ["Yes"]}]});
        assert!(parse(&one_option).unwrap_err().contains("2 to 4 options"));
        let twice = json!({"questions": [{"question": "Pick", "options": ["A", "a"]}]});
        assert!(parse(&twice).unwrap_err().contains("twice"));
        let blank = json!({"questions": [{"question": " ", "options": ["A", "B"]}]});
        assert!(parse(&blank).unwrap_err().contains("no `question`"));
        let five: Vec<Value> = (0..5).map(|i| json!({"question": format!("Q{i}?"), "options": ["A", "B"]})).collect();
        assert!(parse(&json!({"questions": five})).unwrap_err().contains("got 5"));
    }

    #[test]
    fn words_the_answers_for_the_model() {
        let q = parse(&json!({"questions": [
            {"question": "Which database?", "options": ["PostgreSQL", "SQLite"]},
            {"question": "Which features?", "options": ["Auth", "Billing"], "multiSelect": true}
        ]}))
        .unwrap();
        let out = answered(&q, &["SQLite".into(), " Auth, Billing ".into()]);
        assert!(!out.is_error);
        assert_eq!(
            out.content,
            "The user answered your questions: \"Which database?\"=\"SQLite\", \"Which features?\"=\"Auth, Billing\". Go on with these answers in mind."
        );
        match out.display {
            Some(Display::Answers { answers }) => {
                assert_eq!(answers[1], Answer { question: "Which features?".into(), answer: "Auth, Billing".into() });
            }
            other => panic!("unexpected display {other:?}"),
        }
        assert!(dismissed().is_error);
    }
}
