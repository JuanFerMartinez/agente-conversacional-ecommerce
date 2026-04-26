# E-commerce Conversational Agent

> A deterministic-first customer support agent for e-commerce, powered by local CSV data, lightweight RAG over markdown policies, and optional LLM-based response polishing.

## Overview

This project implements a conversational assistant designed for a retail or marketplace support experience. It can answer questions about:

- product catalog and product discovery
- stock availability
- active promotions
- shipping, returns, and warranty policies
- customer orders after multi-turn authentication

The system was built for a challenge scenario with an emphasis on:

- control over business logic
- traceability of every tool call
- low token usage
- simple local data sources
- natural multi-turn conversation

## Architecture

The solution combines deterministic routing and business logic with optional LLM-based rewriting for the final answer. The model is not responsible for core business decisions such as authentication, order lookup, policy retrieval, or stock resolution.

### General Agent Flow

![General Architecture](arquitectura_general.png)

### Layered Architecture

![Layered Architecture](arquitectura_por_capas.png)

## How It Works

### 1. Intent routing

The agent first classifies the user message into one of the supported intent families:

- `FAQ`
- `POLITICAS`
- `PRODUCTOS`
- `PEDIDO_MONTO`
- `PEDIDO_ESTADO`

Routing is deterministic first, with an LLM fallback only when rules are not confident enough.

### 2. Entity extraction

The system tries to recover:

- categories
- brands
- product references
- subtype hints such as `phones`, `laptops`, or `TVs`

This lets short follow-up questions reuse earlier context naturally.

### 3. Tool-based business logic

The assistant does not hallucinate business data. Instead, it queries local CSV-backed tools for:

- products
- promotions
- stock
- customers
- orders
- shipments
- tracking

### 4. Policy retrieval

Policy answers come from markdown documents under `policies/`. Retrieval is done with lightweight token matching and topic bucketing instead of embeddings.

### 5. Final response generation

Once the answer has already been computed, the project may use an OpenAI model to rewrite it into a cleaner customer-facing response. If the API is unavailable, the deterministic answer is returned directly.

## Main Features

- Deterministic-first orchestration
- Multi-turn authentication with DNI plus phone
- Lightweight conversational memory
- Product discovery by category, brand, subtype, and budget
- Stock lookup at general, category, brand, and product levels
- Promotion lookup by global scope, category, or brand
- Policy answers through markdown retrieval
- Order history, order status, order amount, and order detail queries
- Tool tracing for observability and auditing

## Repository Structure

```text
core/
  agent.py       Main orchestration logic
  auth.py        Authentication helpers
  rag.py         Markdown policy retrieval
  response.py    Final answer rewriting and fallback
  router.py      Intent routing
  tools.py       CSV-backed business queries

data/
  *.csv          Local challenge datasets
  README.md      Technical appendix and data notes

policies/
  *.md           Shipping, returns, and warranty policies

session_context.py  In-memory session state and trace storage
.env.example        Example environment configuration
requirements.txt    Python dependencies
```

## Supported User Journeys

### Catalog and stock

Users can ask broad questions such as:

- `What do you sell?`
- `Show me Samsung phones`
- `Do you have stock for TVs?`
- `What is the cheapest laptop you have?`

### Promotions

Examples:

- `What promotions do you have?`
- `Any discounts for Xiaomi?`
- `Show promotions in electronics`

### Policies

Examples:

- `What is your return policy?`
- `How long is the warranty?`
- `Do you ship to all Colombia?`

### Orders

Examples:

- `I want to check my order`
- `What is the status of my latest order?`
- `Do I have more orders?`
- `Show me the total for order 123`

Order information is protected behind authentication.

## Authentication Flow

To access order details, the assistant requires:

- `DNI`
- `phone number`

Authentication is:

- multi-turn
- session-based
- validated against `customers.csv`

Once authenticated, the agent can answer order-specific follow-ups without asking for credentials again during the same session.

## Session Memory

The agent stores lightweight conversation state in memory, including:

- last intent
- current domain
- active category, brand, subtype, or product anchor
- recent turns
- pending authentication state
- last selected order context

This memory is what makes short follow-up turns like `and for Samsung?` or `what about the total?` work naturally.

## Tracing and Observability

Every relevant tool call is recorded through the trace system in [`session_context.py`](session_context.py).

This makes it possible to inspect:

- what tool was called
- with which inputs
- what data came back

That design is especially useful for debugging, evaluation, and challenge review.

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a local `.env` file from `.env.example` and provide your OpenAI key if you want final-answer rewriting enabled.

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o
```

If the key is missing or the API is unavailable, the assistant still works with deterministic fallback responses.

## Running the Project

From the repository root:

```bash
python core/agent.py
```

To exit the console:

- `salir`
- `exit`
- `quit`

## Example Conversation

```text
User: what do you sell?
Assistant: overview of available catalog categories

User: and in phones?
Assistant: phone options using follow-up memory

User: I want to review my order
Assistant: asks for DNI and phone

User: 123456789
Assistant: asks for missing phone

User: 3001234567
Assistant: authenticates and returns order information
```

## Design Decisions

- Deterministic business logic first
- LLM only for final phrasing, not business-critical reasoning
- CSV files instead of a database
- Markdown retrieval instead of vector search
- Lightweight in-memory session state
- Explicit tool trace logging

## Security and Data Notes

This repository contains local challenge datasets. Some CSV files may contain customer-like or operational fields such as:

- identity numbers
- phone numbers
- email addresses
- addresses
- partial payment-card metadata

For a public GitHub repository, sensitive or customer-like CSV files should stay excluded from version control. The current `.gitignore` already protects the local `.env` file and the most sensitive datasets.

Never commit a real API key to GitHub. Use `.env.example` as the public template and keep `.env` private.

## Limitations

- session state is in memory only
- no multi-user concurrency support
- no vector database or semantic embeddings
- deterministic matching depends on the shape and quality of local CSV data
- policy retrieval is lexical, not semantic

## Technical Appendix

The supplementary technical notes for the challenge live in [data/DATASETS.md](data/DATASETS.md).

## License

This project currently has no explicit open-source license. If you plan to publish it publicly, add a license that matches your intended usage.
