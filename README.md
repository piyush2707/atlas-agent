# Atlas

Atlas is a small AI agent that finishes tasks on its own. You give it a goal and it works in a loop: plan a step, use a tool, check the result, repeat. It runs on Claude through the Anthropic API.

I built it at Welvox as the base for a much bigger general-purpose agent. The idea is to keep the core small and safe, then add abilities one layer at a time. Right now it covers the core loop, extra tools through MCP, optional Docker isolation, skills and memory.

## What it can do

Built-in tools:

- `read_file` and `list_files` read from the workspace
- `write_file` creates or overwrites a file (asks first)
- `run_python` runs code and returns the output (asks first)
- `fetch_url` reads a public web page as plain text
- `remember` and `forget` save and remove notes between runs (ask first)
- `load_skill` reads an installed skill when a task needs it

On top of that, any tool from an MCP server you configure shows up next to these. Those ask for approval too, unless you mark the server as trusted.

## Quick start

You need Python 3.10 or newer and an Anthropic API key.

```
git clone <your-repo-url>
cd atlas-agent
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=your-key
pytest
```

Run one task:

```
atlas "Print the first 20 primes with a script and save them to primes.txt"
```

Or run `atlas` on its own for interactive mode. Everything the agent reads or writes lives in `workspace/`, and it shows you what it wants to do before any action that needs approval.

Three commands work without an API key:

```
atlas --list-skills
atlas --show-memory
atlas --clear-memory
```

## Settings

All optional. Set them as environment variables.

- `ATLAS_MODEL`: Claude model to use (default `claude-sonnet-5-5`)
- `ATLAS_WORKSPACE`: folder the agent may use (default `./workspace`)
- `ATLAS_MAX_STEPS`: steps per task (default `20`)
- `ATLAS_MAX_TOTAL_TOKENS`: token budget per task (default `200000`)
- `ATLAS_EXEC_TIMEOUT`: seconds before running code is stopped (default `30`)
- `ATLAS_MCP_CONFIG`: MCP config file (default `atlas.mcp.json`)
- `ATLAS_MCP_TIMEOUT`: seconds before an MCP call is stopped (default `60`)
- `ATLAS_SANDBOX`: `none` or `docker` (default `none`)
- `ATLAS_SANDBOX_IMAGE`: image for the sandbox (default `python:3.12-slim`)
- `ATLAS_SANDBOX_MEMORY`: memory cap for the sandbox (default `512m`)
- `ATLAS_SANDBOX_CPUS`: CPU cap for the sandbox (default `1`)
- `ATLAS_SKILLS_DIR`: where skills live (default `skills`)
- `ATLAS_MEMORY_FILE`: where notes are saved (default `atlas_memory.json`)

## MCP servers

Copy `atlas.mcp.example.json` to `atlas.mcp.json` and list the servers you want:

```json
{
  "servers": {
    "example": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-everything"],
      "env": { "SOME_TOKEN": "${SOME_TOKEN}" },
      "trusted": false
    }
  }
}
```

Tool names get the server name as a prefix, like `example__echo`. Secrets go in as `${NAME}` references to your shell variables, never as literal values. A server only receives the variables you list for it, so your API key stays out of its reach. If a server fails to start, Atlas says so and carries on without it. A missing config file just means no MCP servers.

## Docker sandbox

By default, code runs in a plain subprocess with limits. For anything you don't fully trust, turn on Docker:

```
export ATLAS_SANDBOX=docker
```

Code then runs in a container with no network, a read-only filesystem, no extra Linux capabilities, and caps on memory, CPU and processes. Only the workspace is mounted. The first run downloads the Python image. If Docker isn't available, Atlas refuses to start instead of quietly running code without isolation. Because the container has no network, it can't install packages.

## Skills

A skill is a folder with a `SKILL.md` that tells Atlas how to handle one kind of task:

```
skills/write-report/SKILL.md
```

```markdown
---
name: write-report
description: Write a short, clear report from files in the workspace. Use when asked to summarise or write up findings.
---

Your instructions here.
```

The name must match the folder name, and the description must fit on one line. Atlas only puts names and descriptions in its prompt, then loads the full text when a task matches. Skills are instructions you chose to install. They can't change the safety rules or skip approvals, but only install skills you trust.

## Memory

Atlas can keep short notes between runs, such as a preference you told it. Saving or removing a note asks for your approval. Notes live in a private file outside the workspace, and obvious secrets like API keys are refused. They reach the model as plain data, not as instructions. You can read them with `atlas --show-memory` and wipe them with `atlas --clear-memory`.

## How it stays safe

- File tools can't leave the workspace, including through `../`, absolute paths or symlinks.
- `fetch_url` only reaches public sites. A host name is looked up once and every address must be public. The request then goes to that exact address, so DNS tricks can't swap in a private one. Redirects get the same treatment, and proxy settings are ignored on purpose.
- Local code runs in a separate process with a timeout, memory and file size limits, a capped output size and a clean environment, so your API key never reaches it.
- Writing files, running code, saving notes and using untrusted MCP tools all need your approval. With no approver, they are refused.
- Results from tools, MCP servers and web pages are treated as untrusted data, never as instructions.
- Step and token limits stop runaway loops.

## Known limits

- Without Docker, `run_python` is not a real sandbox. Approved code can do anything your user account can do.
- MCP servers run on your machine outside Docker with your user's permissions. Only add servers you trust.
- The secret filter for memory is best effort. It catches common key formats, not every secret.
- The Docker integration is tested against a stand-in for the `docker` command, not a live Docker engine. If something looks off on your machine, please tell me.
- Developed and tested on Linux. macOS and Windows haven't been tested, and the local resource limits are skipped on Windows.
- Behind a corporate proxy, `fetch_url` won't work, because it ignores proxy settings by design.
- There is no web search yet. Atlas can read a page if it has the URL.

## Roadmap

1. Core loop and basic tools (done)
2. MCP support, Docker isolation, safer web fetching (done)
3. Skills and memory (done)
4. Browser control and multiple agents working together
5. A public evaluation suite to measure how good it really is

## Layout

```
atlas/
  agent.py        the loop
  cli.py          the command line
  config.py       settings
  safety.py       path and URL checks
  mcp_client.py   MCP servers
  memory.py       notes between runs
  skills.py       skills
  tools/          files, python, web
skills/           installed skills
tests/            the test suite (150+ tests)
workspace/        where the agent reads and writes
```
