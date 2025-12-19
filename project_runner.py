from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from autogen_agentchat import EVENT_LOGGER_NAME, TRACE_LOGGER_NAME
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, SourceMatchTermination
from autogen_agentchat.teams import DiGraphBuilder, GraphFlow
from autogen_agentchat.ui import Console

from autogen_ext.models.openai import OpenAIChatCompletionClient


def make_ollama_client(base_url: str, model: str, *, temperature: float = 0.0, max_tokens: int = 2048):
    return OpenAIChatCompletionClient(
        model=model,
        base_url=base_url,
        api_key="ollama",
        temperature=temperature,
        max_tokens=max_tokens,
        parallel_tool_calls=False,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": False,
            "family": "mistral",
        },
    )


def build_team(base_url: str, model_main: str, out_dir: Path) -> GraphFlow:
    out_dir.mkdir(parents=True, exist_ok=True)

    client_main = make_ollama_client(base_url, model_main, temperature=0.2, max_tokens=4096)

    projektleiter = AssistantAgent(
        name="Projektleiter",
        model_client=client_main,
        system_message=(
            "You are Projektleiter.\n"
            "Task: Convert the user request into: Problem, Acceptance Criteria, Constraints/Assumptions, Questions.\n"
            "Be concise and unambiguous.\n"
            "Do NOT propose implementation details beyond high-level ACs.\n"
        ),
        reflect_on_tool_use=False,
        tool_call_summary_format="{result}",
    )

    senior_laravel = AssistantAgent(
        name="SeniorLaravel",
        model_client=client_main,
        system_message=(
            "You are SeniorLaravel for PHP 8.2+ / Laravel 10+.\n"
            "You receive the analyzed task from Projektleiter and implement it completely.\n"
            "Rules:\n"
            "- Analyze the requirements and create the architecture yourself.\n"
            "- Provide detailed implementation plan and code structure.\n"
            "- Use Laravel 10+ features and best practices.\n"
            "- Ensure idempotency: if id exists, no remote calls.\n"
            "- Be thorough and production-ready.\n"
        ),
        reflect_on_tool_use=True,
        tool_call_summary_format="{result}",
    )

    reviewer = AssistantAgent(
        name="Reviewer",
        model_client=client_main,
        system_message=(
            "You are CodeReviewer.\n"
            "Review the implementation plan and code from SeniorLaravel.\n"
            "Check correctness, security, Laravel conventions, test coverage.\n"
            "End your message with exactly one line:\n"
            "REVIEW: PASS\n"
            "or\n"
            "REVIEW: FAIL\n"
        ),
        reflect_on_tool_use=True,
        tool_call_summary_format="{result}",
    )

    done = AssistantAgent(
        name="Done",
        model_client=client_main,
        system_message=(
            "You are Done.\n"
            "Provide a final concise delivery note:\n"
            "- what was planned/designed\n"
            "- next steps for implementation\n"
            "Do not propose further work.\n"
        ),
        reflect_on_tool_use=False,
        tool_call_summary_format="{result}",
    )

    def review_pass(msg) -> bool:
        t = msg.to_model_text().upper().strip()
        result = "REVIEW: PASS" in t
        if result:
            print(f"✅ Review PASSED, going to Done", file=sys.stderr)
        return result

    def review_fail(msg) -> bool:
        t = msg.to_model_text().upper().strip()
        result = "REVIEW: FAIL" in t
        if result:
            print(f"❌ Review FAILED, going back to SeniorLaravel", file=sys.stderr)
        return result

    builder = DiGraphBuilder()
    builder.add_node(projektleiter).add_node(senior_laravel).add_node(reviewer).add_node(done)
    
    builder.set_entry_point(projektleiter)
    print(f"🔗 Entry point: Projektleiter", file=sys.stderr)

    builder.add_edge(projektleiter, senior_laravel)
    print(f"🔗 Edge added: Projektleiter -> SeniorLaravel", file=sys.stderr)
    
    builder.add_edge(senior_laravel, reviewer)
    print(f"🔗 Edge added: SeniorLaravel -> Reviewer", file=sys.stderr)
    builder.add_edge(reviewer, done, condition=review_pass)
    builder.add_edge(reviewer, senior_laravel, condition=review_fail)

    graph = builder.build()
    print(f"📊 Graph built: {len(builder.get_participants())} participants", file=sys.stderr)
    
    try:
        graph.graph_validate()
        print(f"✅ Graph validation passed", file=sys.stderr)
    except Exception as e:
        print(f"❌ Graph validation failed: {e}", file=sys.stderr)
        raise

    term = SourceMatchTermination("Done") | MaxMessageTermination(100)
    team = GraphFlow(
        participants=builder.get_participants(),
        graph=graph,
        termination_condition=term,
        name="ProjectTeam",
        description="Projektleiter -> SeniorLaravel -> Reviewer -> (Done or back to SeniorLaravel)",
    )
    print(f"✅ Team created: {team.name}", file=sys.stderr)
    return team


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://192.168.178.185:11434/v1", help="Ollama OpenAI-compatible base URL")
    parser.add_argument("--model", default="ministral-3:14b", help="Main model name in Ollama")
    parser.add_argument("--out", default="./out", help="Output directory for generated files")
    parser.add_argument("--task-file", default=None, help="Read task from file instead of stdin")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()
    
    if args.debug:
        logging.basicConfig(level=logging.WARNING)
        
        trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
        trace_logger.addHandler(logging.StreamHandler(sys.stderr))
        trace_logger.setLevel(logging.DEBUG)
        
        event_logger = logging.getLogger(EVENT_LOGGER_NAME)
        event_logger.addHandler(logging.StreamHandler(sys.stderr))
        event_logger.setLevel(logging.DEBUG)
    
    out_dir = Path(args.out).resolve()
    print(f"📁 Output directory: {out_dir}", file=sys.stderr)

    task = ""
    if args.task_file:
        task = Path(args.task_file).read_text(encoding="utf-8")
    else:
        if not sys.stdin.isatty():
            task = sys.stdin.read()
        else:
            print("Paste the task spec (multiple lines, end with CTRL-D or empty line):\n")
            lines = []
            try:
                while True:
                    line = input()
                    if not line.strip():
                        break
                    lines.append(line)
                task = "\n".join(lines)
            except (EOFError, KeyboardInterrupt):
                task = "\n".join(lines)
        
        if not task.strip():
            print("No input received. Please provide a task.")
            sys.exit(1)

    team = build_team(
        base_url=args.base_url,
        model_main=args.model,
        out_dir=out_dir,
    )

    await Console(team.run_stream(task=task), output_stats=True)


if __name__ == "__main__":
    asyncio.run(main())

