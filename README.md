# ⚔️ AI Debate Arena

Multi-agent AI debate tool — give it a topic, pick your personas, watch them argue, get a conclusion.

## Install

```bash
pip install -e .
```

## Setup

Set your API key (works with OpenRouter, OpenAI, or any OpenAI-compatible endpoint):

```bash
export OPENROUTER_API_KEY="sk-or-..."
# or
export OPENAI_API_KEY="sk-..."
```

## Usage

### Run a debate

```bash
debate run "Should we migrate our monolith to microservices?"
```

### Pick specific personas

```bash
debate run "Should we adopt remote-first work?" -p optimist,pessimist,analyst,pragmatist
```

### Use different models per persona

```bash
debate run "Is TypeScript better than Python for backend?" \
  --model openai/gpt-4o-mini \
  --model-analyst anthropic/claude-sonnet-4
```

### Adjust rounds

```bash
debate run "Should we build or buy?" -r 5
```

### Save output

```bash
debate run "AI in education" --save-md debate.md --save-json debate.json
```

### List available personas

```bash
debate list
```

### Show model pricing

```bash
debate models
```

### Estimate cost before running

```bash
debate estimate "Should we go public?" -p optimist,pessimist,analyst -r 3 -m anthropic/claude-sonnet-4
```

## Available Personas

| Key | Persona | Style |
|-----|---------|-------|
| `optimist` | 🌟 The Optimist | Opportunity-focused, growth mindset |
| `pessimist` | 🌧️ The Pessimist | Risk-aware, contingency planning |
| `analyst` | 📊 The Analyst | Data-driven, framework-based |
| `pragmatist` | 🔧 The Pragmatist | Practical, execution-focused |

## How It Works

1. **Round 1**: Each persona gives their initial take on the topic
2. **Round 2+**: Each persona reads previous arguments and responds — agreeing, disagreeing, or building on points
3. **Judge**: A neutral agent reads the full transcript and produces a structured conclusion with:
   - Points of agreement
   - Points of disagreement
   - Key tradeoffs
   - Final recommendation
   - Confidence level

## Architecture

```
src/debate_arena/
├── cli.py          # Click CLI entry point
├── models.py       # LLM calls, pricing, token tracking
├── personas.py     # Persona loading from YAML
├── engine.py       # Debate orchestration
├── cost.py         # Cost estimation and reporting
├── output.py       # Terminal, markdown, JSON output
└── personas/       # YAML persona definitions
    ├── optimist.yaml
    ├── pessimist.yaml
    ├── analyst.yaml
    └── pragmatist.yaml
```

## Adding Custom Personas

Create a YAML file in `src/debate_arena/personas/`:

```yaml
name: "The Innovator"
emoji: "🚀"
system_prompt: |
  You are The Innovator. You see unconventional solutions and challenge
  the status quo. You ask "what if we did the opposite?" and push for
  bold, creative approaches...
```

## License

MIT
