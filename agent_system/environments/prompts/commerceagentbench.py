COMMERCEAGENTBENCH_TEMPLATE = """CommerceAgentBench task: {task_id}
{instruction}
{history}
Step {step} of {max_steps}. Current observation:
{observation}

Return one JSON tool call enclosed in <action>...</action>. Available actions:
<action>{{"tool":"list"}}</action>
<action>{{"tool":"read","path":"workspace/FILE","offset":0}}</action>
<action>{{"tool":"write","path":"outputs/FILE","content":"TEXT","append":false}}</action>
<action>{{"tool":"finish"}}</action>
Use exact listed paths. Read takes an optional character offset and can also inspect your outputs.
Write replaces the file unless append is true. Encode newlines as \\n in JSON strings.
Finish submits all outputs; the last step submits automatically."""
