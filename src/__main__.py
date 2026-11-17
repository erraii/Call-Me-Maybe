"""Run the constrained function-calling pipeline."""

import argparse
import json
import sys
from pathlib import Path
from src.validation import validate_prompts, validate_functions
from src.function_catalog import find_function
from src.file_io import read_json


def main() -> int:
    """Validate CLI inputs, generate calls, and return an exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--functions_definition", type=Path,
        default=Path("data/input/functions_definition.json"),
    )
    parser.add_argument(
        "--input", type=Path,
        default=Path("data/input/function_calling_tests.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/output/function_calls.json"),
    )
    args = parser.parse_args()
    print(
        "\n"
        "  ┌──────────────────────────────────────────┐\n"
        "  │             CALL ME MAYBE                │\n"
        "  │     Natural language → Function calls    │\n"
        "  └──────────────────────────────────────────┘\n"
    )
    functions_path = args.functions_definition
    prompts_path = args.input
    output_path = args.output

    try:
        functions = validate_functions(read_json(functions_path))
        requests = validate_prompts(read_json(prompts_path))

        if not functions:
            raise ValueError("No function definitions were provided.")

        function_names = [function.name for function in functions]
        if any(not name or not name.isascii() for name in function_names):
            raise ValueError("Function names must be non-empty ASCII.")

        if not requests:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text("[]\n", encoding="utf-8")
            print(f"Wrote 0 results to {output_path}.")
            return 0

        # Load the model only after validating both input files.
        from llm_sdk import Small_LLM_Model

        from src.argument_generation import generate_arguments

        model = Small_LLM_Model()
        stop_ids = {
            model.encode(marker)[0].tolist()[0]
            for marker in ("<|im_end|>", "<|endoftext|>")
        }

        available_functions = "\n".join(
            f"{function.name}: {function.description}"
            for function in functions
        )
        instruction = (
            "Select the function that best matches the request.\n"
            "Return only the function name, without explanation."
        )

        name_token_texts: dict[int, str] = {}
        argument_token_texts: dict[int, str] = {}
        tokens_prepared = False
        max_name_steps = max(map(len, function_names)) + 1
        results: list[dict[str, object]] = []

        for request in requests:
            prompt = (
                "<|im_start|>user\n"
                f"{instruction}\n"
                "Available functions:\n"
                f"{available_functions}\n"
                f"Request: {request.prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
                "<think>\n\n</think>\n\n"
            )
            input_ids: list[int] = model.encode(prompt)[0].tolist()
            generated_ids: list[int] = []

            for _ in range(max_name_steps):
                logits = model.get_logits_from_input_ids(input_ids)

                if not tokens_prepared:
                    # Reuse the decoded token pieces across requests.
                    for token_id in range(len(logits)):
                        if token_id in stop_ids:
                            continue

                        text = model.decode([token_id])
                        if text and text.isascii():
                            argument_token_texts[token_id] = text
                        if text and any(
                            text in name for name in function_names
                        ):
                            name_token_texts[token_id] = text

                    tokens_prepared = True

                current_text = model.decode(generated_ids)
                allowed_ids = [
                    token_id
                    for token_id, piece in name_token_texts.items()
                    if any(
                        name.startswith(current_text + piece)
                        for name in function_names
                    )
                ]

                # A partial name cannot terminate generation.
                if current_text in function_names:
                    allowed_ids.extend(stop_ids)

                if not allowed_ids:
                    raise ValueError(
                        f"No valid continuation for {current_text!r}."
                    )

                next_id = max(
                    allowed_ids,
                    key=lambda token_id: logits[token_id],
                )
                if next_id in stop_ids:
                    break

                input_ids.append(next_id)
                generated_ids.append(next_id)
            else:
                raise ValueError("Function selection reached the token limit.")

            selected_name = model.decode(generated_ids)
            selected_function = find_function(functions, selected_name)
            arguments = generate_arguments(
                model=model,
                request=request.prompt,
                function=selected_function,
                token_texts=argument_token_texts,
            )

            results.append({
                "prompt": request.prompt,
                "name": selected_function.name,
                "parameters": arguments,
            })

        # Write the array only after all requests have been processed.
        payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")

    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    except KeyboardInterrupt:
        print("Error: Generation interrupted.", file=sys.stderr)
        return 130

    print(f"Wrote {len(results)} results to {output_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
