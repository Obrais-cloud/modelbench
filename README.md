# modelbench

Benchmark speed and throughput of your local Ollama models. Measures generation tokens/sec, prompt processing speed, and time-to-first-token across different context sizes.

Companion to [localeval](https://github.com/braisrevalderia/localeval) (quality) and [promptcmp](https://github.com/braisrevalderia/promptcmp) (comparison).

## Usage

```bash
# List available models
python modelbench.py list

# Benchmark all local models across all context sizes
python modelbench.py run

# Benchmark specific models
python modelbench.py run --models deepseek-r1:latest,llama3.3:latest

# Benchmark only small context
python modelbench.py run --context small

# Save markdown report
python modelbench.py run --save
```

## What it measures

| Metric | Description |
|--------|-------------|
| **TTFT** | Time to first token (prompt processing time) |
| **Gen tok/s** | Generation throughput (tokens per second) |
| **Prompt tok/s** | Prompt evaluation throughput |
| **Gen tokens** | Total tokens generated |
| **Total time** | Wall-clock time for the full request |

## Context sizes

- **small** (~50 tokens) - Short Q&A
- **medium** (~200 tokens) - Documentation-style writing
- **large** (~500 tokens) - Detailed technical analysis

## Requirements

- Python 3.11+
- Ollama running locally
- `requests`, `rich`

```bash
pip install requests rich
```
