*This project has been created as part of the 42 curriculum by ecakiray.*

# Call Me Maybe

## Description

Call Me Maybe translates natural-language requests into a function name and
typed arguments. It uses Qwen/Qwen3-0.6B through the supplied local LLM SDK.
The application produces calls; it does not execute the selected functions.

Function names and argument objects are constrained during token generation.
The outer results array is serialized with Python's JSON library.

## Instructions

Requirements: Python 3.10+, uv, and sufficient disk space for the SDK
dependencies and downloaded model. Linux uses the CPU Torch index configured
in pyproject.toml. The first model load requires internet access; offline
inference requires a complete model cache.

On a 42 workstation, from the project root, use:

```bash
# Run in this terminal, before installing or loading the model.
source scripts/env-42.sh
echo "$UV_PROJECT_ENVIRONMENT"
echo "$HF_HOME"

make install
make run
```

The script redirects the environment, uv cache, temporary files and model cache
to /goinfre/$USER/call-me-maybe. These settings apply to the current shell and
its children. They must be sourced again in a new terminal. /goinfre is local
workspace storage, not a backup: check the cache when changing workstations.
Do not use ./scripts/env-42.sh to set the parent terminal's environment.

On another machine, omit that script and run uv sync followed by
uv run python -m src. Avoid an unrelated activated virtual environment.

### Example usage

```bash
uv run python -m src
uv run python -m src --help

uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json

make run ARGS="--input data/input/function_calling_tests.json"
make debug
make test TEST_DIR="/goinfre/$USER/call-me-maybe-checks/local_checks/tests"
make lint
make clean
```

make lint runs flake8 . and mypy . with the mandatory subject flags, using
uv's temporary --with tool dependencies. It needs access to the package index
on first use. Lint configuration excludes the supplied SDK and external grader;
student source remains in scope. The repository contains no test or experiment
directories. Local test files are maintained outside the repository.

Default output:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

The supplied subject and Moulinette use prompt/name/parameters and
data/output/function_calls.json. The evaluation sheet contains older
fn_name/args and function_calling_results.json wording. This implementation
follows the supplied subject and actual grader.

## Algorithm explanation

1. Read both JSON files. Pydantic validates the outer lists and function/prompt
   models with strict types and extra fields forbidden. Duplicate function names
   are rejected because lookup would otherwise be ambiguous.
2. Load the model once, after successful input validation. Empty request lists
   produce an empty output array without loading the model.
3. Send function names, descriptions and the request using Qwen's chat format.
4. For each next-token step, retain only tokens whose decoded text extends a
   prefix of an available function name. Stop tokens are permitted only after
   a complete name. Select the highest-scoring permitted token.
5. Find the selected definition and prompt the model to extract its arguments.
6. Test each candidate continuation against the argument-object parser.
   It enforces required keys in definition order and their declared types.
   Number and string state machines recognize incomplete but extendable values,
   valid termination, JSON escapes and Unicode escapes. Integer values use
   numeric rules with decimal/exponent forms disabled; booleans accept only
   true or false.
7. Select the highest-scoring legal continuation. Append its ID both to the
   model context and to the generated reply. Repeat until the object is complete
   or the generation limit is reached.
8. Parse the object, verify Python types, convert number arguments to finite
   floats, and retain integer arguments as Python ints. Booleans are checked
   separately so Python's bool/int inheritance cannot bypass numeric checks.
9. Serialize the final array with allow_nan=False. Output is written only after
   every request succeeds.

Filtering candidates before argmax is equivalent to assigning forbidden logits
negative infinity. It guarantees the structure of successful outputs, not that
the model extracted the correct meaning or that generation always completes.

## Design decisions

- The LLM selects functions; no keyword rules choose a function.
- Only public SDK methods are used. Student modules do not directly import
  torch, transformers or Hugging Face libraries; these belong to the SDK.
- The initial token-text tables are reused across requests.
- Fixed JSON parameter-name spellings are cached with a bounded LRU cache.
- If only one argument token is legal, inference is skipped for that step:
  its score cannot change the choice. The chosen ID still enters the context.
- Existing chat templates, examples and greedy selection are preserved.
- The parser has a fixed parameter order to keep its grammar small.
- The provided SDK and lockfile are preserved; SDK internals are not modified.
- The model's number spelling can be 144; serialization converts it to 144.0
  for the grader's explicit float assertions.

## Performance analysis

The user reported 11/11 on the private Moulinette set before this preparation
pass. They reported runtime around 5 minutes 15 seconds on their workstation.
The subject requires less than 5 minutes: that timing is a remaining issue,
not a verified pass.

This preparation adds small optimizations, but their wall-clock benefit and
real-model accuracy must be measured again on the 42 workstation. They do not
add KV caching or batching. The SDK still processes the accumulated context
on each inference call.

Offline automated checks passed for the parser and simulated generation.
The latest offline run passed 19 unittest methods against the submitted source,
including actual CLI subprocess checks. These do not establish real-model
accuracy, Unicode extraction accuracy, unmatched-request handling, or the runtime
target.

## Challenges faced

- int and float are distinct after JSON parsing. The grader asserts float
  for number parameters and int for integer parameters.
- A leading space in a replacement value changes the result, so strings must
  be extracted without trimming or adding characters.
- Windows paths and quoted text require JSON escape handling.
- Invalid JSON prefixes must be rejected before selection, rather than repairing
  an unconstrained reply after generation.
- Small home quotas require putting dependency/model caches on /goinfre.
- Valid JSON and a semantically correct function call are separate properties.

## Testing strategy

Tests are intentionally stored outside the submission repository. Extract the
separate local-checks package under /goinfre/$USER/call-me-maybe-checks and run
the commands below from the project root. The TEST_DIR variable selects that
external suite; no tests directory is needed in the repository.


```bash
make test TEST_DIR="/goinfre/$USER/call-me-maybe-checks/local_checks/tests"
make lint
```

The optional external unittest suite covers number prefixes, integers, booleans, escapes, mixed
schemas, missing/extra/reordered keys, invalid inputs, duplicate definitions,
masking of high-scoring invalid tokens, float normalization and overflow.
Generation tests use a simulated SDK and do not download a model.

For end-to-end accuracy, place the externally supplied Moulinette in
moulinette/ and run these commands from the project root. Separate fixture
folders prevent prepare_exercises from overwriting the default inputs:

```bash
uv run --project moulinette python -m moulinette \
  prepare_exercises --set public --output "$PWD/moulinette-public"

uv run python -m src \
  --functions_definition moulinette-public/input/functions_definition.json \
  --input moulinette-public/input/function_calling_tests.json \
  --output data/output/public_calls.json

uv run --project moulinette python -m moulinette grade_student_answers \
  --set public --student_answer_path "$PWD/data/output/public_calls.json"

uv run --project moulinette python -m moulinette \
  prepare_exercises --set private --output "$PWD/moulinette-private"

uv run python -m src \
  --functions_definition moulinette-private/input/functions_definition.json \
  --input moulinette-private/input/function_calling_tests.json \
  --output data/output/private_calls.json

uv run --project moulinette python -m moulinette grade_student_answers \
  --set private --student_answer_path "$PWD/data/output/private_calls.json"
```

Only grade a newly successful run. A failed run may leave an older results file
unchanged. Never pass the grader's correction file as student output.

Measure the application with dependencies and model already cached:

```bash
/usr/bin/time -p uv run python -m src \
  --functions_definition moulinette-private/input/functions_definition.json \
  --input moulinette-private/input/function_calling_tests.json \
  --output data/output/private_calls.json
```

Keep download/setup time separate, but include model load and generation in
application runtime. Repeat the same set to check reliability.

## Known limitations and evaluation readiness

- There is no no-match/rejection option. Selection always chooses an available
  function, even for nonsense or unsupported requests. This is an unresolved
  evaluation risk; constrained syntax alone cannot detect semantic mismatch.
- Only primitive number, integer, string and boolean arguments are supported.
  Nested objects, arrays and enum constraints are unsupported.
- Function names must be non-empty ASCII. The generation token table also
  filters out non-ASCII decoded pieces. JSON Unicode escapes are accepted by
  the parser, but arbitrary Unicode extraction is not guaranteed.
- Argument generation has a 128-token limit and returns an error on exhaustion.
- Very large numbers outside finite float range are rejected cleanly.
- The output write is not an atomic filesystem replacement.
- Passing the supplied tests does not prove accuracy on unseen prompts.
- flake8/mypy and full-model tests must be rerun locally on the final revision.
  Offline checks do not establish real-model accuracy or runtime.

The external test package is a local development aid and is not required to
run the submitted program.

## Resources

- Python JSON: https://docs.python.org/3/library/json.html
- Python argparse: https://docs.python.org/3/library/argparse.html
- Python unittest: https://docs.python.org/3/library/unittest.html
- Python pdb: https://docs.python.org/3/library/pdb.html
- Pydantic strict mode: https://docs.pydantic.dev/latest/concepts/strict_mode/
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- JSON specification: https://www.rfc-editor.org/rfc/rfc8259
- The subject, evaluation sheet and supplied llm_sdk are the project-specific
  references. The SDK is external supplied code.

AI was used as a learning assistant to explain tokenization, logits, constrained
decoding, state machines, Pydantic, uv and debugging. It also assisted in writing
and reviewing generation/validation code, preparing tests, build commands and
documentation. The student must understand, run and explain the submitted code;
AI-generated review results do not replace peer evaluation.
