Based on everything we've studied together — RAG, embeddings, vector databases, LangChain, LangGraph, LlamaIndex, agentic workflows, tool calling, MCP, Google ADK, structured outputs, multi-agent systems, human-in-the-loop, checkpointing, and evaluation — I recommend building **one serious, production-style AI project rather than several small demos.**

And having only the Gemini API as your paid resource is absolutely fine. We can build something impressive without paying for OpenAI, Claude, Pinecone, AWS, or other commercial services.

# **My one recommendation: AI Customer Support Agent**



My recommended project

Gemini API as the only paid dependency



[Our Products | Vortex - Smartify AI & PakkaHisab](https://images.openai.com/static-rsc-4/jqLWNKehVK-I8jCG3KL_BKuUypMdlZYahE8BVVweyQsPIo6pKOwgoml691DK1t7vP9Oo6DOWG7V9eeyQILz-YIZt2d024z82-0fsOge8iZGm3I7yLflJ8h51R2TVOICKh3wMiUEnVvYYrxiESetxu6JfOe--JVQyq4UqqSU5bu4?purpose=inline)

[Leading AI Agent Solutions for Customer Support in 2026: What Works, What Breaks, and How to Choose | Lexogrine Blog](https://images.openai.com/static-rsc-4/SnIX3Pz2ytnIUgll9NpsJhm-FEW72veXhINXMb8OcnLqYtbeOmd6gXHgojfaZE5NthEXc2f8aqYVVKOX8ALMkxdsxhHOCMesrdbvURWIRtT0WKR4_jwAX4wrYOo8hLyT3W8WuRN9TUf0y7ITaYXdn0Z7kMNuumETOEvbkJzfnKs?purpose=inline)

[AI Customer Support Dashboard by Cecillia Yo for Yow on Dribbble](https://images.openai.com/static-rsc-4/Y03v26H887B-Zo3N0ihzwuR7V2ondFrYJx-J78tjd82VNV-CUFYJiZ1P4KNcisL9guWqA6CJhh7PzJpCa8zKzxvGQ6pRHzzzcADtN61-xstwmXMaXwrlF-tk9D471rGcpu_RXFNhfy0dIWv_28wHAZKW3jvzsZaxGTCDC1brpUc?purpose=inline)

14

Build an intelligent customer-support system that can understand customer queries, retrieve information from company documents, execute actions through APIs, maintain conversation state, and escalate unresolved cases to a human.

This isn't just a chatbot.

It's an **AI agent that can reason, retrieve, make decisions, use tools, and take actions.**

## **1. What will the project actually do?**

Imagine we're building an AI support system for an e-commerce company.

A customer can ask:

- Where is my order?
- Can I cancel my order?
- What's your return policy?
- My product arrived damaged. What should I do?
- I want to speak to a human.

Your system should handle these situations intelligently.

| Customer request   | Agent's behaviour                          |
| ------------------ | ------------------------------------------ |
| Return policy      | Retrieve relevant information using RAG    |
| Order status       | Call an order-status API                   |
| Cancel order       | Validate request, call cancellation API    |
| Damaged product    | Understand issue and create support ticket |
| Unrecognized issue | Escalate to human                          |
| Follow-up question | Remember previous conversation state       |

The important part: the agent should decide which action is appropriate rather than following a fixed sequence of responses.

## **2. Technologies and architecture**

We will use your existing Python/backend knowledge and the AI frameworks you've studied.

## **Proposed architecture**

**Frontend — React + TypeScript + Vite + Tailwind CSS**

Customer chat · Live LangGraph trace drawer · Inline HITL approvals · Support & evaluation dashboard

**Backend — FastAPI**

REST APIs · Authentication · Request validation

**Agent orchestration — LangGraph**

Intent detection

Decision routing

RAG retrieval

Tool execution

Memory / state

Human escalation

**LLM — Google Gemini API**

Reasoning · Function calling · Structured outputs

**Knowledge base**

ChromaDB / FAISS · Embeddings · RAG

**Business tools**

Order API · Cancellation · Tickets

**Database**

SQLite initially · PostgreSQL later

**Evaluation**

Test datasets · Retrieval and agent metrics

### **Technology selection**

| Component           | Technology                            | Cost                        |
| ------------------- | ------------------------------------- | --------------------------- |
| LLM                 | Gemini API                            | Your existing paid resource |
| Agent orchestration | LangGraph                             | Free/open source            |
| LLM integration     | LangChain                             | Free/open source            |
| Backend             | FastAPI                               | Free                        |
| Frontend            | React + TypeScript + Vite + Tailwind CSS | Free/open source            |
| Vector database     | ChromaDB                              | Free/local                  |
| Embeddings          | Local sentence-transformers initially | Free                        |
| Database            | SQLite / PostgreSQL                   | Free/local                  |
| Validation          | Pydantic                              | Free                        |
| Testing             | Pytest                                | Free                        |
| Deployment          | Docker                                | Free                        |

We will use Gemini's native function calling rather than build a fragile tool-calling mechanism ourselves. Gemini supports describing external functions, receiving structured function calls, executing them in our application, and returning their results to the model.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.cloud.google.com\&sz=32)

Google Cloud Documentation+1



**Important:** We'll use LangGraph as the main orchestration framework. LangChain will support integrations. We won't force LlamaIndex, Google ADK, and multiple other frameworks into the same project just to demonstrate that we know them.

## **3. The AI concepts this project will demonstrate**

This is where the project becomes valuable for your manager.

| What you learned      | Where you'll implement it                                           |
| --------------------- | ------------------------------------------------------------------- |
| Prompt engineering    | System instructions and agent behaviour                             |
| Embeddings            | Convert company documents into vectors                              |
| Chunking              | Split policies and documentation                                    |
| Vector databases      | Store and search embeddings                                         |
| Semantic search       | Retrieve relevant knowledge                                         |
| RAG                   | Ground answers in company documents                                 |
| Hybrid retrieval      | Combine semantic and keyword retrieval                              |
| LangChain             | LLM and retrieval integrations                                      |
| LangGraph             | Stateful agent workflow                                             |
| Conditional edges     | Route requests based on intent                                      |
| Tool/function calling | Execute business operations                                         |
| Structured output     | Validated JSON using Pydantic                                       |
| Short-term memory     | Maintain conversation context                                       |
| Checkpointing         | Persist workflow state                                              |
| Human-in-the-loop     | Request approval before sensitive actions                           |
| MCP                   | Optional integration for exposing tools through a standard protocol |
| Agent evaluation      | Measure success, errors and tool accuracy                           |
| Guardrails            | Prevent unauthorized or unsafe operations                           |

This will demonstrate much more than simply integrating Gemini into a chatbot.

## **4. The actual agent workflow**

Here is an example of how the system should operate.

**Example: Customer wants to cancel an order**

**Customer:** I want to cancel my order #ORD-1024.

**1. Intent classification**

Gemini identifies the intent as `cancel_order`.

**2. LangGraph routing**

The workflow moves to the order validation node.

**3. Tool execution**

Agent calls `get_order_status("ORD-1024")`.

**4. Decision**

Order is eligible for cancellation. Agent requests customer confirmation.

**5. Human-approved action**

Once the customer confirms, the agent calls `cancel_order()`.

**6. Final response**

Your order ORD-1024 has been successfully cancelled.

If the order is already shipped, the agent should not attempt cancellation. It should explain the situation and offer the return process instead.

This demonstrates conditional routing, state management, tool execution, business rules, and human approval in one workflow.

## **5. Development roadmap**

I recommend building this in six phases. Don't try to implement everything simultaneously.

1. **Phase 1 — Backend and basic customer support**
   - Set up FastAPI and Gemini API.
   - Create the chat endpoint.
   - Implement conversation history.
   - Create mock e-commerce APIs.
   - Add order lookup and ticket creation.

   First working demo
2. **Phase 2 — Production-style RAG**
   - Prepare company policy documents.
   - Implement document ingestion.
   - Chunking and embedding generation.
   - Store vectors in ChromaDB.
   - Implement similarity search.
   - Add metadata filtering and retrieval evaluation.
   - Make answers cite their source documents.
3. **Phase 3 — LangGraph agent**
   - Build the state schema.
   - Create nodes and conditional edges.
   - Implement intent classification.
   - Integrate Gemini function calling.
   - Connect order and ticket APIs.
   - Implement retry and error-handling mechanisms.
4. **Phase 4 — Advanced agent capabilities**
   - Conversation memory.
   - Checkpointing.
   - Human-in-the-loop approval.
   - Escalation workflow.
   - Guardrails and authorization.
   - MCP integration for exposing selected business tools.
5. **Phase 5 — Evaluation and production readiness**
   - Create a representative test dataset.
   - Evaluate retrieval quality.
   - Measure answer correctness.
   - Measure tool-call accuracy.
   - Test hallucinations and unauthorized actions.
   - Add structured logging and error tracking.
   - Add automated tests using Pytest.
6. **Phase 6 — Dashboard and presentation**
   - Build a modern React + TypeScript + Vite + Tailwind CSS web application connected to FastAPI.
   - Customer support chat interface with conversation history, inline HITL approve/reject cards, and clickable RAG citation chips.
   - Live agent execution inspector showing LangGraph nodes run, tool executions, and guardrail events.
   - Support desk dashboard for orders, tickets, and escalated cases (with live status/priority updates).
   - Evaluation & analytics dashboard visualizing Phase 5 retrieval, answer correctness, tool accuracy, and safety metrics.
   - Dockerize backend and frontend (`docker-compose.yml`).
   - Prepare a complete architecture document.

**Estimated timeline:** 4–6 weeks at approximately 3–4 focused hours per day. This is a target, not a deadline.

## **6. What can we build without paying for anything else?**

Here is the resource strategy:

| Requirement      | Our solution                |
| ---------------- | --------------------------- |
| LLM              | Gemini API                  |
| Embeddings       | Local Sentence Transformers |
| Vector DB        | ChromaDB                    |
| Business APIs    | Our own FastAPI endpoints   |
| Database         | SQLite                      |
| Frontend         | React + TypeScript + Vite + Tailwind CSS |
| Backend hosting  | Run locally initially       |
| Testing          | Pytest                      |
| Containerization | Docker                      |
| Documentation    | Markdown                    |

One important distinction: we'll create a simulated e-commerce business with our own orders, customers, products, and support tickets. This means we don't need access to paid third-party business APIs.

We also won't need paid hosting for the manager demonstration. A properly working local application is enough.

## **7. What should your manager see?**

I want the final demonstration to show more than a chat window.

[Assisted Support Chatbot by Mitch Butler for Human. on Dribbble](https://images.openai.com/static-rsc-4/k_5lDd6OFrLzb2uRxBXqaZ42hQ3tQzi72seqwlaTcHXmjSJMcQRvpZDQ165zjCemLeMCwZcshwzRcN59GAtOOPTE_FmyVNoQZ4wgrRAvtTGerjNIgduP2Wg7NPExvgFTdGshqV3Gh0eNbtDiEj8RjlSNVb54z1rTHeSm9Lx1tkI?purpose=inline)

**Customer interface**

Ask questions, track orders and request support.

**Agent execution**

Show which nodes ran and which tools were called.

[Tickets table view – Clean Support Management UI by Jason D on Dribbble](https://images.openai.com/static-rsc-4/fmOOeXxfcdYHjUTn2UzIOdo0FG8u42a0ILirvoyPwXgiG3uWnAmxBvbFKIkW1rJCRn69ygv-nv7DKoN8trzY8DN80ywXRLjotJcSEvubdwEECmdNC1b2F2JIOEFw2O2jN7EP2gnALsEWRHFEhmUl2qEM2GxJ4vwW7DlOF4junw8?purpose=inline)

**Support dashboard**

View tickets, escalations and customer requests.

[What are Offline Evaluations and How to Set Them Up for Your AI System Using Maxim AI](https://images.openai.com/static-rsc-4/xquOpSVIvuYC0GSrubjqiv1huXQn6aTGmLWOTx2ZZAKh9CLe0hwW19XEA-sraoT2NxbM2YKQzyvtymDV9jKZwf7RoQul5LekDUsWA21WLaMxZ7o1E5hfPHnRV10N38ShJ2Mii3b14QgUsPzuRVGRrQzRjb9RY_QpOPEaY5C-0t4?purpose=inline)

**Evaluation dashboard**

Show accuracy, retrieval quality and tool execution success.

I'd specifically demonstrate these five scenarios:

1. Ask a question about the return policy and show the RAG retrieval.
2. Ask for an order status and show the actual API call.
3. Request cancellation and demonstrate human confirmation.
4. Ask a follow-up question and demonstrate conversation memory.
5. Ask an unsupported question and demonstrate responsible escalation instead of hallucination.

## **8. What I would deliberately avoid**

To keep this project achievable and technically strong:

- Don't build a multi-agent architecture initially. A well-designed single agent is sufficient.
- Don't use every framework you've learned.
- Don't start with voice integration. Telephony and real-time audio can become a separate project.
- Don't spend time building an unnecessarily complex frontend.
- Don't make the agent autonomous when a business action requires approval.
- Don't claim production readiness without testing, security controls and evaluation.

## **9. My final recommendation**

# **AI Customer Support Agent**

Build this one project

**Project objective**

Build a stateful, tool-using AI customer support agent with RAG, business API integration, human-in-the-loop workflows, and measurable evaluation.

**Core stack**

- Python + FastAPI
- Gemini API
- LangChain + LangGraph
- ChromaDB
- SQLite / PostgreSQL
- React + TypeScript + Vite + Tailwind CSS
- Docker + Pytest

**Final deliverables**

- Working application
- Source code on GitHub
- System architecture diagram
- API documentation
- Evaluation report
- Demonstration video
- Technical README

