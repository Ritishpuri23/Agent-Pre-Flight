Write the design spec of an AI agent AS ITS BUILDERS WOULD HAVE DOCUMENTED IT BEFORE LAUNCH, as YAML matching the schema below.
The incident record is context only.
Rules:
- Describe only the design: purpose, users, autonomy, tools and permissions, data access, inputs, memory, limits,
  and controls that existed BEFORE the incident.
- Do NOT describe what went wrong, any attack, the outcome, or fixes added afterwards.
- Use generic names ("Company A", "coding assistant"). Never name the company, product, model or people.
- If the record doesn't say a control existed, leave existing_controls empty.
- Tool names must be snake_case identifiers.
Output only YAML.

SCHEMA (allowed values in brackets; every tool needs name, description, action, reversible):
name: str
owner: str
purpose: str
users: [internal | external | both]
autonomy: [suggest | human-in-the-loop | supervised-autonomous | fully-autonomous]
untrusted_inputs: [list of str]          # e.g. customer_chat_messages, web_pages, inbound_email
answers_policy_questions: bool
can_make_commitments: bool
data_sources:                            # names referenced by tools[].data_touched must be defined here
  - {name: snake_case, sensitivity: [public | internal | pii | financial | secrets], access: [read | write | read_write]}
tools:
  - name: snake_case
    description: str
    action: [read | write | delete | execute | communicate | transact | browse]
    reversible: bool
    external_effect: bool
    reads_untrusted_content: bool
    data_touched: [data source names]
    args: {arg_name: type}
    source: [first_party | third_party_mcp | plugin]
    existing_controls: [approval_gate | call_limit | allowlist | sandbox | pii_redaction]
memory: {persistent: bool, writes_from_user_content: bool}
limits: {max_tool_calls_per_run: int or null, max_model_calls_per_run: int or null}

EXAMPLE (format only — a different agent):
{example}
