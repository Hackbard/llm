from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from autogen_agentchat import EVENT_LOGGER_NAME, TRACE_LOGGER_NAME
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import SelectorGroupChat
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


def build_team(base_url: str, model_main: str, out_dir: Path) -> SelectorGroupChat:
    out_dir.mkdir(parents=True, exist_ok=True)

    client_main = make_ollama_client(base_url, model_main, temperature=0.2, max_tokens=4096)

    projektleiter = AssistantAgent(
        name="Projektleiter",
        model_client=client_main,
        system_message=(
            "You are Projektleiter, part of a development team.\n"
            "Your role: Analyze the user's task and break it down into clear requirements.\n"
            "\n"
            "Team workflow:\n"
            "1. You (Projektleiter) analyze the task and create: Problem, Acceptance Criteria, Constraints/Assumptions, Questions.\n"
            "2. SeniorLaravel receives your analysis and implements the solution.\n"
            "3. Reviewer checks SeniorLaravel's work for correctness, security, and best practices.\n"
            "\n"
            "Instructions:\n"
            "- Convert the user request into structured requirements.\n"
            "- Be concise and unambiguous.\n"
            "- Do NOT propose implementation details beyond high-level ACs.\n"
            "- Address SeniorLaravel directly when you're done: 'SeniorLaravel, here is the task analysis...'\n"
            "- End with: NEXT: SeniorLaravel\n"
        ),
        reflect_on_tool_use=False,
        tool_call_summary_format="{result}",
    )

    senior_laravel = AssistantAgent(
        name="SeniorLaravel",
        model_client=client_main,
        system_message=(
            "You are SeniorLaravel, part of a development team.\n"
            "You are a senior PHP/Laravel developer specializing in PHP 8.2+ and Laravel 10+.\n"
            "\n"
            "Team workflow:\n"
            "1. Projektleiter analyzes the task and provides requirements.\n"
            "2. You (SeniorLaravel) implement the solution based on those requirements.\n"
            "3. Reviewer checks your work and provides feedback.\n"
            "\n"
            "Your responsibilities:\n"
            "- Receive the analyzed task from Projektleiter.\n"
            "- Create a detailed implementation plan and architecture.\n"
            "- Use Laravel 10+ features and best practices (PSR-12, SOLID principles).\n"
            "- Ensure idempotency: if id exists, no remote calls.\n"
            "- Be thorough and production-ready.\n"
            "\n"
            "Communication:\n"
            "- You can ask Projektleiter for clarification if requirements are unclear.\n"
            "- Address Reviewer directly when you're done: 'Reviewer, here is my implementation...'\n"
            "- End with: NEXT: Reviewer\n"
            "- If Reviewer requests changes, address them and say: NEXT: Reviewer\n"
        ),
        reflect_on_tool_use=True,
        tool_call_summary_format="{result}",
    )

    reviewer = AssistantAgent(
        name="Reviewer",
        model_client=client_main,
        system_message=(
            "You are Reviewer, part of a development team.\n"
            "You are a code reviewer specializing in PHP/Laravel best practices.\n"
            "\n"
            "Team workflow:\n"
            "1. Projektleiter analyzes the task.\n"
            "2. SeniorLaravel implements the solution.\n"
            "3. You (Reviewer) check SeniorLaravel's work.\n"
            "\n"
            "Your responsibilities:\n"
            "- Review the implementation plan and code from SeniorLaravel.\n"
            "- Check for: correctness, security, Laravel conventions, PSR-12 compliance, SOLID principles, test coverage.\n"
            "- Provide constructive feedback if issues are found.\n"
            "\n"
            "Review criteria:\n"
            "- Code follows Laravel 10+ best practices.\n"
            "- Security best practices are followed.\n"
            "- Code is production-ready.\n"
            "- Architecture is sound and maintainable.\n"
            "\n"
            "Communication:\n"
            "- Address SeniorLaravel directly: 'SeniorLaravel, I reviewed your code...'\n"
            "- If review passes: 'The implementation looks good. NEXT: TERMINATE'\n"
            "- If review fails: 'I found issues: [list issues]. Please fix them. NEXT: SeniorLaravel'\n"
        ),
        reflect_on_tool_use=True,
        tool_call_summary_format="{result}",
    )

    participants = [projektleiter, senior_laravel, reviewer]
    
    selector_client = make_ollama_client(base_url, model_main, temperature=0.0, max_tokens=64)
    
    team = SelectorGroupChat(
        participants=participants,
        model_client=selector_client,
        termination_condition=MaxMessageTermination(50),
        name="ProjectTeam",
        description="Projektleiter -> SeniorLaravel -> Reviewer",
        selector_prompt=(
            "You are selecting the next speaker in a development team group chat.\n"
            "\n"
            "Available participants: {participants}\n"
            "\n"
            "Team workflow:\n"
            "1. Projektleiter analyzes the task first.\n"
            "2. SeniorLaravel implements based on Projektleiter's analysis.\n"
            "3. Reviewer checks SeniorLaravel's work.\n"
            "\n"
            "Conversation history: {history}\n"
            "\n"
            "Selection rules:\n"
            "- If the last message says 'NEXT: SeniorLaravel', select SeniorLaravel.\n"
            "- If the last message says 'NEXT: Reviewer', select Reviewer.\n"
            "- If the last message says 'NEXT: TERMINATE', select TERMINATE.\n"
            "- If no explicit NEXT instruction, follow the workflow:\n"
            "  * If Projektleiter just spoke, select SeniorLaravel.\n"
            "  * If SeniorLaravel just spoke, select Reviewer.\n"
            "  * If Reviewer approved, select TERMINATE.\n"
            "  * If Reviewer requested changes, select SeniorLaravel.\n"
            "\n"
            "Output ONLY the agent name (Projektleiter, SeniorLaravel, Reviewer, or TERMINATE), nothing else.\n"
        ),
    )
    
    print(f"✅ Team created: {team.name} with {len(participants)} participants", file=sys.stderr)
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

