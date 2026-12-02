# Smart Customer-Service Assistant (Multi-Agent PoC)

## Project Overview
This is a small assistant for an electronics store in Saudi Arabia. Customers can write in Arabic or English to
report a complaint, ask about a product, ask a general store question, track an order, or check if something
is in stock.

The idea came from a simple problem: support teams answer the same questions all day, and the urgent
complaints end up waiting in the same queue. We split the work between several small agents, each with its
own job and its own data. Serious complaints are passed to a human employee.

The users are the store's customers, and the support employees who pick up the HIGH-priority tickets.

## Project Structure
```
├── main.py           # agents + LangGraph workflow + run
├── tools.py          # data, search, safety checks
├── data/             # CSV dummy data
├── requirements.txt
└── .env.example
```

## Architecture Diagram
```mermaid
flowchart TB
    A[Customer message] --> B[Guard: safety checks]
    B -->|blocked| Z[End]
    B --> C[Planner agent]
    C -->|complaint| D[Complaint agent]
    C -->|product / faq| E[Assistant agent]
    C -->|order / stock| F[Inventory agent]
    D -->|HIGH priority| G[Human handoff: ticket for an employee]
    D -->|normal| W[Writer agent]
    G --> W
    E --> W
    F --> W
    W --> R[Reviewer agent]
    R -->|"score < 7 (max 2 tries)"| W
    R -->|"score >= 7"| Z
```

## Workflow Explanation
1. The guard checks the message first. Empty messages, very long ones and prompt-injection attempts are
   stopped here. It also hides emails and phone numbers before the LLM sees anything.
2. The planner reads the message and picks the intent: complaint, product, faq, order or stock.
3. Based on that, the message goes to one of three agents.
4. If a complaint is HIGH priority, we open a ticket and save it in `tickets_need_approved.csv` with the
   status `WAITING`. The customer is told that one of our employees will get back to them within 24 hours.
5. The writer answers the customer using only the facts the agent found.
6. The reviewer gives the answer a score out of 10. If it's under 7, the writer tries once more
   (Reflection pattern, 2 tries at most).

## Agents and Their Roles
| Agent | Role | Tool |
|---|---|---|
| Planner | Finds the intent | LLM |
| Complaint agent | Finds the complaint category and priority | RAG search on `complaint_categories.csv` |
| Assistant agent | FAQ answers and product suggestions | RAG search on `faq.csv`, filter on `products.csv` |
| Inventory agent | Order tracking and stock | `orders.csv`, `inventory.csv` |
| Writer | Writes the reply | LLM |
| Reviewer | Scores the reply | LLM |

## Why a Multi-Agent System?
We started with the thought of one big prompt, but each type of request needs something different.
Complaints and FAQ questions need a search by meaning. Orders and stock need exact lookups in a table.
Products need a filter on price and storage. Putting all of that in one prompt would be hard to control.

With separate agents, each part stays small. The planner only decides, the three middle agents only collect
facts, the writer only writes and the reviewer only checks. That made it much easier for us to test and fix
things one at a time.

It also cuts down on made-up answers. The writer is only allowed to use the facts from the store data, so it
doesn't invent prices or delivery dates. The reviewer is a second check on top of that. Adding a new type of
request later (repairs, for example) would only need one new agent and one new route.

Safety: input validation, a prompt-injection check, hiding personal data, customers can only see their own
orders (the email has to match), and a human handoff for serious complaints.

Logging: every step is printed with a timestamp and saved to `run.log`, together with the run time.

## Technologies & AI Tools Used
Python, LangGraph, LangChain Groq (`openai/gpt-oss-120b`), FastEmbed (multilingual embedding model
`paraphrase-multilingual-MiniLM-L12-v2`, runs with ONNX), pandas, numpy.

For RAG we use an embedding model. Every FAQ and complaint row, and the customer's message, is turned into a
vector, and we pick the row that is closest in meaning (cosine similarity). This works in both Arabic and
English. The model is about 250 MB and is downloaded into `model_cache/` the first time you run the project.

## Installation and Setup Instructions
Windows:
```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env     # then put your GROQ_API_KEY in .env
```

Mac / Linux:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env       # then put your GROQ_API_KEY in .env
```

## How to Run the Project
```bash
.venv\Scripts\python.exe main.py demo           # 9 examples
.venv\Scripts\python.exe main.py                # chat
```
On Mac / Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## Future Improvements
- Remember the conversation
- A web or WhatsApp interface
- A real database instead of CSV files
- Better search (vector database) for larger data

## SDAIA Academy GitHub Repository Link
https://github.com/SDAIAAcademy
