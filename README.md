# Prodapt AI Operations Center 📡

Prodapt AI Operations Center is an intelligent agentic customer support dashboard for a telecom operator. It aggregates documents, relational databases, NOC data, and billing CRM systems into a single plain-English interface. A **LangGraph Supervisor** routes user inquiries to specialist agents built on **LlamaIndex**, **Google ADK (A2A)**, and **CrewAI** to deliver structured, empathetic, and polished responses.

---

## 🛠️ Architecture & Tech Stack

The system is designed as a multi-agent system with independent microservices:
1. **Orchestration**: A **LangGraph supervisor** maintains shared conversation state, routing questions dynamically based on intent.
2. **Policy RAG**: A **LlamaIndex VectorStoreIndex** queries local policy `.txt` files (roaming, SLA, trade-in, etc.) with persisted embeddings.
3. **Network Analytics**: A **LlamaIndex Semantic SQL Engine** translates natural language into read-only SQL queries to analyze outages and towers.
4. **NOC Network Diagnostics**: A **Google ADK agent** running on **Port 8001** queries live tower performance and incidents.
5. **Billing Resolution**: A **Google ADK agent** running on **Port 8002** checks billing records, flags duplicates, applies credits, and inserts dispute records in SQLite.
6. **Customer Communications**: A **CrewAI sequential crew** drafts and reviews polished emails based on specialist findings.
7. **User Interface**: A **Streamlit Dashboard** featuring real-time system/ADK status indicators and an **Agent Execution Trace** showing intermediate routing steps.

---

## 📂 Project Directory Structure

```
capstone-project/
├── capstone-project-specification.html  # Project specification & guidelines
├── init_db.py                           # SQLite database initializer script
├── requirements.txt                     # Dependencies
├── .env                                 # Environment keys (OpenAI & Gemini API Keys)
├── data/
│   ├── documents/                       # Policy guidelines (roaming_policy.txt, etc.)
│   ├── telecom_ops.db                   # SQLite database (contains sample telecom data)
│   └── vector_index/                    # Persisted LlamaIndex RAG embeddings
├── sql/
│   ├── 01_schema.sql                    # SQLite operational tables
│   └── 02_seed_data.sql                 # Sample towers, outages, and charges
├── llamaindex_rag/
│   ├── document_rag.py                  # Policy PDF/TXT vector search
│   └── sql_semantic_search.py           # Natural language database analytics
├── adk-services/
│   ├── network_diagnostics/
│   │   └── agent.py                     # Network ADK agent on Port 8001
│   └── billing_resolution/
│       └── agent.py                     # Billing ADK agent on Port 8002
├── orchestration/
│   ├── state.py                         # Shared LangGraph AgentState
│   ├── graph.py                         # Supervisor agent routing definition
│   ├── adk_remote_client.py             # Client wrapper connecting LangGraph to ADK agents
│   └── crew_nodes.py                    # CrewAI agents drafting final responses
└── ui/
    └── app.py                           # Streamlit UI dashboard
```

---

## ⚡ Setup Instructions

### 1. Initialize Virtual Environment
Create a Python virtual environment and install the required packages:
```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory and add your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Initialize SQLite Database
Execute the database initialization script. This creates `data/telecom_ops.db` and loads schema & seed data:
```bash
python init_db.py
```

---

## 🚀 Running the Services

To run the complete system, start the following three services in separate terminals:

### Terminal 1: Network Diagnostics ADK Agent (Port 8001)
```bash
python adk-services/network_diagnostics/agent.py
```

### Terminal 2: Billing Resolution ADK Agent (Port 8002)
```bash
python adk-services/billing_resolution/agent.py
```

### Terminal 3: Streamlit UI Dashboard
```bash
streamlit run ui/app.py
```

---

## 🧪 Testing the Scenarios

Once the UI and services are running, open your web browser (usually at `http://localhost:8501`) and run these scenario queries:

### 1. Policy FAQ (LlamaIndex RAG)
* **Query**: `What is the roaming policy for Japan?`
* **Flow**: Supervisor ➔ PolicyRAG ➔ CustomerCommsCrew ➔ FINISH

### 2. Operational SQL Analytics (LlamaIndex Semantic SQL)
* **Query**: `Which region had the most CRITICAL outages recently?`
* **Flow**: Supervisor ➔ NetworkAnalytics ➔ CustomerCommsCrew ➔ FINISH

### 3. Live Diagnostics (Network ADK Agent)
* **Query**: `My 5G keeps dropping near Austin tower TX-512. Please diagnose.`
* **Flow**: Supervisor ➔ NetworkDiagnosticsADK ➔ CustomerCommsCrew ➔ FINISH

### 4. Billing Dispute & Resolution (Billing ADK Agent)
* **Query**: `Customer CUST-10002 was charged twice for Unlimited Plus. Investigate and apply credit.`
* **Flow**: Supervisor ➔ BillingResolutionADK ➔ CustomerCommsCrew ➔ FINISH
* **Actions Performed**:
  - The billing agent looks up the account and double-checks duplicate charges.
  - Inserts a dispute record in the `billing_disputes` SQLite table using `create_billing_dispute`.
  - Inserts a credit adjustment in `billing_credits` and updates the customer's balance in `billing_accounts`.

### 5. Multi-Worker Combined Flow
* **Query**: `We had a 6-hour outage in the Midwest. Am I eligible for an SLA credit and what does policy say?`
* **Flow**: Supervisor ➔ NetworkAnalytics ➔ PolicyRAG ➔ CustomerCommsCrew ➔ FINISH
