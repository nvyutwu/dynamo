// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use dynamo_parsers_v2::Tool;
use serde_json::{Map, Value};

static LENGTH_VIOLATIONS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static THREAD_LENGTH_VIOLATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LengthBound {
    min_length: Option<u64>,
    max_length: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LengthViolation {
    pub argument: String,
    pub length: u64,
    pub min_length: Option<u64>,
    pub max_length: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct StringLengthBounds {
    tools: HashMap<String, HashMap<String, LengthBound>>,
}

fn length_bound(schema: &Map<String, Value>) -> Option<LengthBound> {
    let mut bound = LengthBound {
        min_length: schema.get("minLength").and_then(Value::as_u64),
        max_length: schema.get("maxLength").and_then(Value::as_u64),
    };
    for option in schema
        .get("allOf")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        if let Some(min) = option.get("minLength").and_then(Value::as_u64) {
            bound.min_length = Some(bound.min_length.map_or(min, |current| current.max(min)));
        }
        if let Some(max) = option.get("maxLength").and_then(Value::as_u64) {
            bound.max_length = Some(bound.max_length.map_or(max, |current| current.min(max)));
        }
    }
    (bound.min_length.is_some() || bound.max_length.is_some()).then_some(bound)
}

impl StringLengthBounds {
    pub(crate) fn from_tools(tools: &[Tool]) -> Self {
        let tools = tools
            .iter()
            .filter_map(|tool| {
                let properties = tool.parameters.get("properties")?.as_object()?;
                let bounds: HashMap<_, _> = properties
                    .iter()
                    .filter_map(|(key, schema)| {
                        Some((key.clone(), length_bound(schema.as_object()?)?))
                    })
                    .collect();
                (!bounds.is_empty()).then(|| (tool.name.clone(), bounds))
            })
            .collect();
        Self { tools }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub(crate) fn has_tool(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    pub(crate) fn violations(&self, name: &str, arguments: &Value) -> Vec<LengthViolation> {
        let (Some(bounds), Some(arguments)) = (self.tools.get(name), arguments.as_object()) else {
            return Vec::new();
        };
        let mut violations: Vec<_> = arguments
            .iter()
            .filter_map(|(key, value)| {
                let bound = bounds.get(key)?;
                let length = value.as_str()?.chars().count() as u64;
                (bound.min_length.is_some_and(|min| length < min)
                    || bound.max_length.is_some_and(|max| length > max))
                .then(|| LengthViolation {
                    argument: key.clone(),
                    length,
                    min_length: bound.min_length,
                    max_length: bound.max_length,
                })
            })
            .collect();
        violations.sort_by(|left, right| left.argument.cmp(&right.argument));
        violations
    }

    pub(crate) fn check(&self, family: &str, name: &str, arguments: &Value) -> usize {
        let violations = self.violations(name, arguments);
        #[cfg(test)]
        THREAD_LENGTH_VIOLATIONS.with(|count| count.set(count.get() + violations.len() as u64));
        for violation in &violations {
            let total = LENGTH_VIOLATIONS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(
                family,
                tool = name,
                argument = %violation.argument,
                length = violation.length,
                min_length = ?violation.min_length,
                max_length = ?violation.max_length,
                total,
                why = "tool_argument_length_violation",
                "tool call string argument outside its schema length; passed through unchanged"
            );
        }
        violations.len()
    }

    pub(crate) fn check_serialized(&self, family: &str, name: &str, arguments: &str) -> usize {
        if !self.tools.contains_key(name) {
            return 0;
        }
        match serde_json::from_str::<Value>(arguments) {
            Ok(arguments) => self.check(family, name, &arguments),
            Err(_) => 0,
        }
    }
}

#[cfg(test)]
pub(crate) fn length_violations_total() -> u64 {
    LENGTH_VIOLATIONS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn thread_length_violations() -> u64 {
    THREAD_LENGTH_VIOLATIONS.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, parameters: Value) -> Tool {
        Tool {
            name: name.to_string(),
            description: None,
            parameters,
            strict: None,
        }
    }

    fn write_file() -> Tool {
        tool(
            "write_file",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "maxLength": 10},
                    "content": {"type": "string", "minLength": 3, "maxLength": 2000},
                    "note": {"allOf": [{"type": "string", "maxLength": 8}, {"minLength": 2}]},
                    "free": {"type": "string"},
                    "count": {"type": "integer", "maximum": 3}
                }
            }),
        )
    }

    #[test]
    fn tools_without_string_bounds_are_skipped() {
        let bounds = StringLengthBounds::from_tools(&[
            tool(
                "plain",
                json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            ),
            tool("none", Value::Null),
        ]);
        assert!(bounds.is_empty());
    }

    #[test]
    fn arguments_within_bounds_have_no_violations() {
        let bounds = StringLengthBounds::from_tools(&[write_file()]);
        let arguments = json!({
            "path": "a/b.txt",
            "content": "é".repeat(2000),
            "note": "ok",
            "free": "x".repeat(10_000),
            "count": 99
        });
        assert!(bounds.violations("write_file", &arguments).is_empty());
        assert_eq!(bounds.check("kimi_k3", "write_file", &arguments), 0);
    }

    #[test]
    fn out_of_bounds_arguments_are_reported_in_code_points() {
        let bounds = StringLengthBounds::from_tools(&[write_file()]);
        let arguments = json!({
            "path": "0123456789a",
            "content": "ab",
            "note": "123456789",
            "free": "",
        });
        assert_eq!(
            bounds.violations("write_file", &arguments),
            vec![
                LengthViolation {
                    argument: "content".to_string(),
                    length: 2,
                    min_length: Some(3),
                    max_length: Some(2000),
                },
                LengthViolation {
                    argument: "note".to_string(),
                    length: 9,
                    min_length: Some(2),
                    max_length: Some(8),
                },
                LengthViolation {
                    argument: "path".to_string(),
                    length: 11,
                    min_length: None,
                    max_length: Some(10),
                },
            ]
        );
        assert_eq!(
            bounds
                .violations("write_file", &json!({"content": "é".repeat(2001)}))
                .len(),
            1
        );
    }

    #[test]
    fn check_counts_violations_and_leaves_arguments_unchanged() {
        let bounds = StringLengthBounds::from_tools(&[write_file()]);
        let serialized = json!({"path": "x".repeat(50)}).to_string();
        let before = length_violations_total();
        let before_thread = thread_length_violations();
        assert_eq!(
            bounds.check_serialized("kimi_k3", "write_file", &serialized),
            1
        );
        assert!(length_violations_total() > before);
        assert_eq!(thread_length_violations(), before_thread + 1);
        assert_eq!(serialized, json!({"path": "x".repeat(50)}).to_string());
    }

    #[test]
    fn unknown_tools_and_invalid_arguments_are_ignored() {
        let bounds = StringLengthBounds::from_tools(&[write_file()]);
        let long_path = json!({"path": "x".repeat(50)}).to_string();
        assert_eq!(bounds.check_serialized("kimi_k3", "other", &long_path), 0);
        assert_eq!(
            bounds.check_serialized("kimi_k3", "write_file", "{\"path\":"),
            0
        );
        assert!(bounds.has_tool("write_file"));
        assert!(!bounds.has_tool("other"));
        assert_eq!(bounds.check("kimi_k3", "write_file", &json!(["path"])), 0);
    }
}
