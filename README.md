# Production Customer Support Agent – Quick Start

**Production-grade customer support agent with 6 hardening layers, prompt injection defense, error handling, circuit breaker, and cost tracking.**

## ⚡ Installation

```bash
# 1. Setup virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your OpenAI API key (optional for testing)
export OPENAI_API_KEY="sk-your-api-key"
# Note: .env is ignored by .gitignore for security
```

## 🚀 Run

```bash
python app.py
```

**Output:**
- ✅ Runs 17 integrated tests (all pass with mocks, no API needed)
- ✅ Demonstrates all 6 production hardening layers
- ✅ Shows injection detection, error handling, circuit breaker, cost tracking
- ✅ Displays final cost summary

## 📁 Project Structure

```
agentic-day3-production/
├── app.py                      # Main entry point (1,363 lines)
│                               # Contains: All tests + demo + 6 layers
├── config.py                   # Configuration & logging setup
├── prompt_manager.py           # YAML prompt loading
├── requirements.txt            # Dependencies (langchain, openai, python-dotenv)
├── .gitignore                  # Excludes .env (keeps API key safe)
├── README.md                   # This file
│
└── prompts/
    └── support_agent_v1.yaml   # Versioned system prompt (v1.0)
```

## 🎯 What's Included

### **6 Production Hardening Layers** (all in app.py)

| Layer | Feature | Implementation |
|-------|---------|-----------------|
| **1** | Prompt Injection Defense | Regex patterns block 10+ attack types |
| **2** | Error Handling | Exponential backoff retries (2^n seconds) |
| **3** | Circuit Breaker | Singleton pattern blocks cascading failures |
| **4** | Cost Calculation | Per-token pricing for 3 LLM models |
| **5** | Budget Enforcement | Session-level spending limits |
| **6** | Output Validation | Blocks dangerous content in responses |

### **17 Integrated Tests** (all in app.py)

- **9 Scenario Runners:** Normal success, rate limits, timeouts, context overflow, auth errors, circuit breaker states
- **8 Integration Tests:** Injection detection, cost tracking, output validation, budget enforcement

All tests run automatically with mock invoker (no API calls needed).

## 💡 Basic Usage

```python
from prompt_manager import PromptManager

# Load YAML prompt
prompt_mgr = PromptManager(prompts_dir="prompts")
prompt_data = prompt_mgr.load_prompt("support_agent_v1.yaml")
system_prompt = prompt_mgr.compile_system_prompt(prompt_data)

# Your production code here
# (All safety layers already integrated in app.py)
```

## ✅ Key Features

- ✅ **Prompts as Code** – YAML-based, version-controlled system prompt
- ✅ **Injection Defense** – 10+ regex patterns for attack detection
- ✅ **Smart Retries** – Rate limits retry with backoff, auth errors fail fast
- ✅ **Circuit Breaker** – Singleton instance prevents cascading failures
- ✅ **Cost Tracking** – Per-call pricing, session budgets, JSON logging
- ✅ **Output Validation** – Blocks harmful content in LLM responses
- ✅ **Production Ready** – All layers tested and integrated

## 🧪 Testing

All 17 tests run automatically when you execute:

```bash
python app.py
```

**Test Categories:**
1. **Injection Detection** – Normal queries pass, attacks are blocked
2. **Error Handling** – Retries on rate limits, fails fast on auth errors
3. **Circuit Breaker** – Opens after failures, half-open after timeout
4. **Cost Tracking** – Accurate calculations, budget enforcement
5. **Output Validation** – Detects dangerous markers in responses
6. **Integration** – All layers work together correctly

## 📊 Example Output

```
===============================================================================
TEST 1: Normal success
===============================================================================
Success: True, Attempts: 1, Content: Paris is the capital of France...

===============================================================================
TEST 2: Rate limit (429) → backoff → retry → success
===============================================================================
Success: True, Attempts: 2

...

===============================================================================
READY FOR PRODUCTION ✓
===============================================================================

✓ All 17 tests passed
✓ Injection detection working
✓ Error handling with retries configured
✓ Circuit breaker initialized (singleton)
✓ Cost tracking & budget enforcement ready
✓ Output validation enabled
```

## ⚠️ Important Notes

1. **API Key Safety** – `.env` is in `.gitignore`, never commit it
2. **Singleton Circuit Breaker** – Shared state across all requests (critical for production)
3. **Budget per Session** – Create new `SessionCostTracker` for each user session
4. **YAML Versioning** – Update `prompts/support_agent_v1.yaml` for prompt changes
5. **Mock Tests** – All 17 tests use mock invoker, no API calls or costs

## 📚 Reference

- **app.py** – Complete implementation with inline documentation
- **prompt_manager.py** – YAML prompt loading and compilation
- **prompts/support_agent_v1.yaml** – System prompt with security guards

---

**Status:** ✅ Production-ready with 6 hardening layers, 17 tests, all-in-one architecture.
