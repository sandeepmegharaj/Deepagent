---
title: Deep Agents
emoji: 🤖
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
---

# Deep Agents

Deep Agents is an enterprise-ready multi-agent AI system powered by Azure AI Services and Azure OpenAI Service. It orchestrates specialized autonomous agents using GPT-4o to perform complex reasoning, live web research with citations, automated dataset profiling, and interactive visual analytics within a ChatGPT-style workspace.

---

## Key Features

### Azure AI–Powered Intelligence

- Deployed on Azure AI Foundry and Azure OpenAI Service using enterprise-grade GPT-4o models.
- Secure API gateway integration with support for custom endpoints, high-throughput workloads, and fallback routing.

### Three Autonomous Specialist Agents

- **Research Agent:** Conducts multi-step web research, validates sources, and produces cited findings.
- **Data Analyst:** Performs deterministic data-quality audits, statistical profiling, missing-value analysis, and automated chart generation.
- **Structured Researcher:** Extracts schema-compliant research outputs with confidence metrics and validated references.

### Modern Conversational Interface

- Clean, dark, ChatGPT-style interface.
- Full-width message composer, model selector, file-attachment badges, and collapsible execution logs.

### Interactive Data Visualizations

- Generates responsive Plotly charts directly in the conversation, including bar, line, scatter, box, pie, and heatmap visualizations.

### Document and Tabular Processing

- Efficient text extraction from PDFs and multi-sheet Excel workbooks.
- Resource-bounded processing designed for reliable handling of uploaded files.

### Scalable Memory and Context Management

- Stateful session tracking and thread checkpointing.
- Supports both in-memory workspaces and persistent backend storage for long-running agent workflows.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| AI and Model Layer | Azure AI Services, Azure OpenAI Service (GPT-4o), Groq |
| Agent Architecture | DeepAgents multi-agent engine, stateful orchestration |
| Frontend and UI | Streamlit, custom vanilla CSS, dark minimalist design |
| Data and Visual Analytics | Pandas, Plotly Express, OpenPyXL, PyPDF |
| Search and Discovery | Tavily Web Intelligence API |
| State and Checkpointing | Thread memory saver, persistent key-value store |
