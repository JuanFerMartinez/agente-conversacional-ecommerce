# Data Appendix

This folder contains the local datasets used by the e-commerce conversational agent challenge.

## Purpose

The CSV files act as a lightweight local data layer for:

- catalog search
- stock availability
- promotions
- customer authentication
- order lookup
- shipment and tracking queries

The project intentionally avoids a database and keeps all data access inside [`core/tools.py`](../core/tools.py).

## Dataset Groups

### Catalog data

- `brands.csv`
- `categories.csv`
- `products.csv`
- `stock.csv`
- `promotions.csv`

### Customer and order data

- `customers.csv`
- `customer_emails.csv`
- `addresses.csv`
- `cards.csv`
- `orders.csv`
- `order_items.csv`
- `shipments.csv`
- `tracking.csv`

## Important Publication Note

Some files in this directory contain customer-like or sensitive operational fields, including identity numbers, phone numbers, email addresses, physical addresses, and partial payment-card metadata.

Because of that, a public GitHub repository should not track the full contents of every CSV file by default. The repository root includes a `.gitignore` configuration that excludes the most sensitive datasets from public version control.

## Data Access Pattern

All data reads are performed through helper functions in [`core/tools.py`](../core/tools.py). That layer:

- loads CSV rows as dictionaries
- applies deterministic filters
- computes compact summaries
- records trace metadata for each business query

This keeps the orchestration logic in `core/agent.py` simpler and easier to audit.

## Authentication Dependency

Order-related flows depend on customer authentication using:

- `dni`
- `phone`

Those credentials are validated against `customers.csv` before any order details are returned.

## Policy Files

The `data/` folder does not contain policy text. Policies are stored separately under [`policies/`](../policies/) and are retrieved by the markdown RAG layer in [`core/rag.py`](../core/rag.py).
